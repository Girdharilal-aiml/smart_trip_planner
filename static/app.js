
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = { destinations: [], plan: null, expenses: [], planKey: "" };
  const CATEGORIES = ["food", "transportation", "activities", "accommodation", "shopping", "other"];

  // ---------- helpers ----------
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const money = (v, cur) => {
    if (v == null || !isFinite(v)) return "–";
    try { return new Intl.NumberFormat(undefined, { style: "currency", currency: cur, maximumFractionDigits: cur === "IDR" || cur === "PKR" ? 0 : 2 }).format(v); }
    catch { return `${Math.round(v).toLocaleString()} ${cur}`; }
  };
  const api = async (url, body) => {
    const res = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
    let data = {};
    try { data = await res.json(); } catch { /* non-JSON error page */ }
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
    return data;
  };
  const store = {
    get(k) { try { return JSON.parse(localStorage.getItem(k) || "null"); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
  };
  const setStatus = (msg, err = false) => { const s = $("status"); s.textContent = msg; s.className = "status" + (err ? " err" : ""); };
  const dest = () => state.destinations.find((d) => d.city === $("city").value);
  const both = (v) => { // amount in local currency plus the display currency when different
    const p = state.plan; if (!p) return "";
    const main = money(v, p.currency);
    return p.display.rate && p.display.currency !== p.currency ? `${main} <small>≈ ${money(v * p.display.rate, p.display.currency)}</small>` : main;
  };

  // ---------- form setup ----------
  async function init() {
    try {
      const [d, u] = await Promise.all([api("/api/destinations"), api("/api/users")]);
      state.destinations = d.destinations;
      $("city").innerHTML = d.destinations.map((x) => `<option value="${esc(x.city)}">${esc(x.city)}, ${esc(x.country)}</option>`).join("");
      $("user_id").insertAdjacentHTML("beforeend", u.users.map((x) => `<option value="${x.user_id}">${esc(x.label)}</option>`).join(""));
      $("foot").textContent = `Available models: collaborative = ${d.status.collaborative || "n/a"}; content = ${d.status.content || "n/a"}. Active recommendation components depend on destination and available data. Prices are dataset estimates, not live quotes.`;
      const t = new Date(); $("start_date").min = t.toISOString().slice(0, 10);
      await onCityChange();
    } catch (e) { setStatus(e.message, true); }
  }

  async function onCityChange() {
    const d = dest(); if (!d) return;
    $("budget_currency").value = d.currency;
    $("budget").placeholder = d.currency === "IDR" ? "e.g. 1500000" : "e.g. 40000";
    $("interests").innerHTML = d.interests.map((i) => `<label class="chip"><input type="checkbox" value="${esc(i)}"><span>${esc(i)}</span></label>`).join("");
    const panel = $("rate-panel"), list = $("rate-list");
    if (!d.has_ratings) { panel.classList.add("hidden"); list.innerHTML = ""; return; }
    panel.classList.remove("hidden");
    try {
      const { places } = await api("/api/popular?city=" + encodeURIComponent(d.city));
      list.innerHTML = places.map((p) => `<div class="rate-row"><span>${esc(p.name)}</span>
        <select data-item="${p.item_id}" aria-label="Your rating for ${esc(p.name)}"><option value="">–</option>${[1, 2, 3, 4, 5].map((n) => `<option>${n}</option>`).join("")}</select></div>`).join("");
    } catch { list.innerHTML = ""; }
  }

  function payload() {
    const ratings = [...document.querySelectorAll("#rate-list select")].filter((s) => s.value)
      .map((s) => ({ item_id: Number(s.dataset.item), rating: Number(s.value) }));
    return {
      city: $("city").value, days: $("days").value, start_date: $("start_date").value, budget: $("budget").value,
      budget_currency: $("budget_currency").value, travel_style: document.querySelector("input[name=style]:checked").value,
      interests: [...document.querySelectorAll("#interests input:checked")].map((i) => i.value),
      only_interests: $("only_interests").checked, user_id: $("user_id").value || null,
      user_ratings: ratings, display_currency: $("display_currency").value,
    };
  }

  // ---------- rendering ----------
  function recommendationMode(p) {
    // Describe only components that contributed to the displayed recommendations.
    // A model can be loaded globally without having usable data for this destination.
    const rows = p.recommendations || [];
    const has = (field) => rows.some((r) => Number(r[field] || 0) > 1e-9);
    const cf = has("w_cf"), cb = has("w_cb"), prior = has("w_prior");

    if (cf && cb && prior) return "Hybrid: collaborative + content + public ratings";
    if (cf && cb) return "Hybrid: collaborative + content";
    if (cf && prior) return "Hybrid: collaborative + public ratings";
    if (cb && prior) return "Cold start: interests/content + public ratings";
    if (cf) return "Collaborative filtering: user-rating history";
    if (cb) return p.mode === "content_only"
      ? "Content-based: similar places and/or selected interests"
      : "Cold start: interest-based content recommendations";
    if (prior) return "Cold start: public-rating ranking";
    return "Unranked: no rating or preference signal; catalog order";
  }

  function renderPlan(p) {
    state.plan = p;
    state.planKey = `exp:${p.city}|${p.days}|${p.budget.total}`;
    state.expenses = store.get(state.planKey) || [];
    const b = p.budget;
    const notes = p.notes.concat(p.itinerary.warnings);
    $("results").innerHTML = `
      <div class="summary">
        <div class="stat"><span>Total budget</span><b>${both(b.total)}</b></div>
        <div class="stat"><span>Planned attractions</span><b>${both(b.planned_activities)}</b></div>
        <div class="stat"><span>Left of attraction budget</span><b>${both(b.unspent_activity_budget)}</b></div>
        <div class="stat"><span>Recommendation mode</span><b style="font-size:14px">${esc(recommendationMode(p))}</b></div>
      </div>
      <div class="notes" ${notes.length ? "" : "hidden"}><ul>${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div>
      <p class="score-note">Ranking scores help order the options. They are model scores, not exact interest-match percentages or probabilities.</p>
      <div class="tabs" role="tablist">
        <button class="tab" role="tab" data-tab="itinerary" aria-selected="true">Itinerary</button>
        <button class="tab" role="tab" data-tab="recs" aria-selected="false">Recommendations</button>
        <button class="tab" role="tab" data-tab="budget" aria-selected="false">Budget &amp; expenses</button>
      </div>
      <div id="tab-itinerary">${itineraryHTML(p)}</div>
      <div id="tab-recs" class="hidden">${recsHTML(p)}</div>
      <div id="tab-budget" class="hidden">${budgetHTML(p)}</div>`;
    document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));
    bindExpenses(); refreshExpenses();
  }

  function showTab(name) {
    document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
    ["itinerary", "recs", "budget"].forEach((n) => $("tab-" + n).classList.toggle("hidden", n !== name));
  }

  function itineraryHTML(p) {
    return p.itinerary.days.map((d) => {
      const w = d.weather, bad = w.is_bad_weather;
      const wx = w.weather_known ? `${esc(w.description)} · ${Math.round(w.temp_min)}–${Math.round(w.temp_max)}°C · ${w.rain_mm} mm rain${bad ? " · outdoor stops avoided" : ""}` : "Weather not checked";
      const stops = d.stops.map((s, i) => `
        ${i > 0 ? `<li class="travel" aria-hidden="true">↓ about ${s.travel_min_from_previous} min travel</li>` : ""}
        <li class="stop">
          <div class="time">${esc(s.start)}<small>to ${esc(s.end)}</small></div>
          <div><h3>${esc(s.name)}</h3>
            <div class="meta"><span class="tagpill">${esc(s.category)}</span><span class="tagpill">${esc(s.setting)}</span>
              <span>${s.duration_min} min${s.duration_estimated ? " (est.)" : ""}</span><span>rank score ${Math.round(s.score * 100)}/100</span></div>
            <p class="why">${esc(s.why)}</p></div>
          <div class="cost">${s.cost === 0 ? "Free" : both(s.cost)}</div>
        </li>`).join("");
      return `<article class="panel day"><div class="day-head"><h3>Day ${d.day}${d.date ? " · " + esc(d.date) : ""}</h3>
        <span class="wx ${bad ? "bad" : ""}">${wx}</span></div>
        ${d.stops.length ? `<ul class="stops">${stops}</ul><div class="free-day" style="padding-top:0">Day total: ${both(d.day_cost)} · ${Math.floor(d.day_minutes / 60)} h ${d.day_minutes % 60} min including travel</div>`
          : `<div class="free-day">${esc(d.note)}</div>`}</article>`;
    }).join("");
  }

  function recsHTML(p) {
    if (!p.recommendations.length) return `<div class="panel">No attractions match these filters.</div>`;
    const hasCF = p.recommendations.some((r) => (r.w_cf || 0) > 0);
    const hasCB = p.recommendations.some((r) => (r.w_cb || 0) > 0);
    const hasPrior = p.recommendations.some((r) => (r.w_prior || 0) > 0);
    const legendItems = [
      hasCF ? `<span><b style="background:var(--cf)"></b>Collaborative</span>` : "",
      hasCB ? `<span><b style="background:var(--cb)"></b>Content / interests</span>` : "",
      hasPrior ? `<span><b style="background:var(--pr)"></b>Public rating</span>` : "",
    ].filter(Boolean).join("");
    return `${legendItems ? `<div class="legend" style="margin-bottom:10px">${legendItems}</div>` : ""}
      <div class="cards">${p.recommendations.map((r, i) => `
      <article class="panel rec">
        <div class="top1"><div><span class="rank">#${i + 1}</span><h3>${esc(r.name)}</h3></div><div class="score" title="Ranking score, not a match percentage">${Math.round(r.score * 100)}</div></div>
        <div class="bar" role="img" aria-label="Score parts: collaborative ${Math.round(r.cf_part * 100)}, content ${Math.round(r.cb_part * 100)}, rating ${Math.round(r.prior_part * 100)}">
          <i style="width:${r.cf_part * 100}%;background:var(--cf)"></i><i style="width:${r.cb_part * 100}%;background:var(--cb)"></i><i style="width:${r.prior_part * 100}%;background:var(--pr)"></i></div>
        <div class="meta"><span class="tagpill">${esc(r.category)}</span><span class="tagpill">${esc(r.setting)}</span>
          <span>${r.price_local === 0 ? "Free" : both(r.price_local)}</span><span>${Math.round(r.duration_min)} min${r.duration_estimated ? " (est.)" : ""}</span>
          ${r.rating != null ? `<span>★ ${r.rating.toFixed(1)}</span>` : ""}</div>
        <p class="why">${esc(r.why)}</p>
        ${r.description ? `<small>${esc(r.description.slice(0, 160))}${r.description.length > 160 ? "…" : ""}</small>` : ""}
      </article>`).join("")}</div>`;
  }

  function budgetHTML(p) {
    const b = p.budget, planned = b.planned_activities;
    const rows = [["Food (reserve)", b.food_reserve], ["Transport (reserve)", b.transport_reserve], ["Attractions (planned)", planned], ["Attractions (unused)", b.unspent_activity_budget]];
    return `<div class="panel"><h3>Estimated budget split</h3>
      <div class="split" style="margin-top:12px">${rows.map(([l, v]) => `<div class="split-row"><span>${l}</span><div class="track"><i style="width:${Math.min(100, v / b.total * 100)}%"></i></div><span>${both(v)}</span></div>`).join("")}</div>
      <small>Food and transport are reserves (25% and 10% of the budget), not itemised estimates.</small></div>
      <div class="panel"><h3>Expense tracker</h3>
        <small>Actual spending, in ${esc(p.currency)}. Saved in this browser only.</small>
        <div class="exp-form">
          <select id="exp-cat" aria-label="Category">${CATEGORIES.map((c) => `<option>${c}</option>`).join("")}</select>
          <input id="exp-amt" inputmode="decimal" placeholder="Amount" aria-label="Amount">
          <input id="exp-desc" maxlength="60" placeholder="Description (optional)" aria-label="Description">
          <button id="exp-add" type="button">Add</button></div>
        <p class="status" id="exp-status"></p>
        <div id="exp-summary"></div><ul class="exp-list" id="exp-list"></ul></div>`;
  }

  // ---------- expenses ----------
  function bindExpenses() {
    $("exp-add").addEventListener("click", async () => {
      const entry = { category: $("exp-cat").value, amount: $("exp-amt").value, description: $("exp-desc").value };
      const trial = state.expenses.concat(entry);
      try { await summary(trial); state.expenses = trial; store.set(state.planKey, trial); $("exp-amt").value = ""; $("exp-desc").value = ""; $("exp-status").textContent = ""; refreshExpenses(); }
      catch (e) { $("exp-status").textContent = e.message; $("exp-status").className = "status err"; }
    });
  }
  const summary = (list) => api("/api/expenses/summary", { total_budget: state.plan.budget.total, expenses: list,
    planned_by_category: { food: state.plan.budget.food_reserve, transportation: state.plan.budget.transport_reserve, activities: state.plan.budget.planned_activities } });

  async function refreshExpenses() {
    if (!$("exp-summary")) return;
    try {
      const s = await summary(state.expenses);
      $("exp-summary").innerHTML = `<div class="summary" style="margin-top:6px">
        <div class="stat"><span>Spent</span><b>${both(s.total_spent)}</b></div>
        <div class="stat"><span>Remaining</span><b>${both(s.remaining)}</b></div>
        ${s.is_over_budget ? `<div class="stat"><span>Over budget by</span><b class="over">${both(s.over_budget_by)}</b></div>` : ""}</div>`;
      $("exp-list").innerHTML = state.expenses.map((e, i) => `<li><span>${esc(e.category)}${e.description ? " · " + esc(e.description) : ""}</span>
        <span>${esc(Number(String(e.amount).replace(/,/g, "")).toLocaleString())} <button type="button" data-del="${i}" aria-label="Delete expense" style="padding:0 8px">×</button></span></li>`).join("");
      document.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => {
        state.expenses.splice(Number(b.dataset.del), 1); store.set(state.planKey, state.expenses); refreshExpenses(); }));
    } catch (e) { $("exp-summary").textContent = e.message; }
  }

  // ---------- events ----------
  $("city").addEventListener("change", onCityChange);
  $("brief").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const btn = $("go"); btn.disabled = true; setStatus("Planning… (checking weather and exchange rates)");
    try { renderPlan(await api("/api/plan", payload())); setStatus(""); }
    catch (e) { setStatus(e.message, true); }
    finally { btn.disabled = false; }
  });
  init();
})();
