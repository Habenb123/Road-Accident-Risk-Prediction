/* ==========================================================================
   ROAD RISK INTELLIGENCE — FULL ROAD MAP, ROAD INTEL & AI SAFETY AGENT
   ========================================================================== */

const API_BASE = "";

const TIER_COLOR = {
  low: "#22e5a0",
  moderate: "#38bdf8",
  high: "#f59e0b",
  critical: "#f43f5e",
};

const state = {
  view: "command",
  railMode: "agent",
  selectedYear: "ALL",
  selectedBorough: null,
  selectedHotspotId: null,
  selectedPoint: null, // { lat, lon }
  currentRoadIntel: null,
  distMode: "road_type",
  activityMode: "hourly",
  visibleTiers: new Set(["low", "moderate", "high", "critical"]),
  mapData: null,
  hotspots: [],
  summary: null,
  health: null,
  modelIntel: null,
  // Leaflet objects
  map: null,
  boroughLayer: null,
  hotspotLayer: null,
  targetLayer: null,
};

function fmtNum(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "--";
  return Number(n).toLocaleString("en-GB");
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function formatBotMarkdown(text) {
  return escapeHtml(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(API_BASE + url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
  return res.json();
}

/* ==========================================================================
   BOOT & DATA LOADING
   ========================================================================== */
async function init() {
  bindNavigation();
  bindFilters();
  bindPredictorForm();
  bindAgentChat();
  initLeafletMap();

  try {
    const [health, mapData, hotspotsRes, summaryRes, intelRes, ollamaRes] = await Promise.all([
      fetchJson("/api/v1/health"),
      fetchJson("/api/v1/map/london"),
      fetchJson("/api/v1/hotspots?limit=60"),
      fetchJson("/api/v1/dashboard/summary"),
      fetchJson("/api/v1/model/metrics"),
      fetchJson("/api/v1/agent/models").catch(() => ({ available: false, models: [] })),
    ]);

    const sel = document.getElementById("ollama-model-select");
    if (sel && ollamaRes.available && ollamaRes.models.length > 0) {
      sel.innerHTML = ollamaRes.models
        .map(
          (m) =>
            `<option value="${escapeHtml(m)}" ${m === ollamaRes.default_model ? "selected" : ""}>OLLAMA · ${escapeHtml(m)}</option>`
        )
        .join("");
    } else if (sel) {
      sel.innerHTML = `<option value="">LOCAL · XGBOOST</option>`;
    }

    state.health = health;
    state.mapData = mapData;
    state.hotspots = hotspotsRes.hotspots || [];
    state.summary = summaryRes;
    state.modelIntel = intelRes;

    renderHotspotList();
    renderBoroughOverlay();
    renderHotspotMarkers();
    renderAnalytics();
    renderModelIntel();
    runPrediction();

    // Auto-inspect the #1 DBSCAN hotspot on boot so user immediately sees causes, precautions & AI briefing
    if (state.hotspots.length > 0) {
      const top = state.hotspots[0];
      state.selectedHotspotId = top.id;
      renderHotspotList();
      await inspectRoadAt(top.latitude, top.longitude, false);
    }
  } catch (err) {
    console.error("Initialization error:", err);
    document.getElementById("scope-subtitle").textContent =
      "API CONNECTION ERROR — ENSURE FASTAPI BACKEND IS RUNNING ON PORT 8000";
  }
}

/* ==========================================================================
   FULL ZOOMABLE LONDON STREET MAP (LEAFLET + DARK TACTICAL TILES)
   ========================================================================== */
function initLeafletMap() {
  const map = L.map("london-leaflet-map", {
    center: [51.509, -0.118],
    zoom: 11,
    minZoom: 10,
    maxZoom: 18,
    zoomControl: false,
  });

  L.control.zoom({ position: "topright" }).addTo(map);

  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors · STATS19 DfT",
  }).addTo(map);

  state.map = map;
  state.boroughLayer = L.layerGroup().addTo(map);
  state.hotspotLayer = L.layerGroup().addTo(map);
  state.targetLayer = L.layerGroup().addTo(map);

  // Click ANY road anywhere on the map to inspect causes, precautions & AI briefing
  map.on("click", (e) => {
    const { lat, lng } = e.latlng;
    state.selectedHotspotId = null;
    renderHotspotList();
    inspectRoadAt(lat, lng, true);
  });
}

function renderBoroughOverlay() {
  if (!state.map || !state.mapData) return;
  state.boroughLayer.clearLayers();

  for (const b of state.mapData.boroughs) {
    const latlngs = b.polygon.map(([lon, lat]) => [lat, lon]);
    L.polygon(latlngs, {
      color: "rgba(56, 189, 248, 0.25)",
      weight: 1,
      fillColor: "#0e3a66",
      fillOpacity: state.selectedBorough === b.code ? 0.22 : 0.06,
      interactive: false, // Let clicks pass cleanly to roads underneath
    }).addTo(state.boroughLayer);
  }
}

function renderHotspotMarkers() {
  if (!state.map) return;
  state.hotspotLayer.clearLayers();

  for (const hs of state.hotspots) {
    if (!state.visibleTiers.has(hs.tier)) continue;
    const color = TIER_COLOR[hs.tier] || "#38bdf8";
    const radius = hs.tier === "critical" ? 7.5 : hs.tier === "high" ? 6 : 4.8;

    // Outer tactical halo
    L.circleMarker([hs.latitude, hs.longitude], {
      radius: radius + 5,
      color: color,
      weight: 1,
      opacity: 0.45,
      fillColor: color,
      fillOpacity: 0.14,
      interactive: false,
    }).addTo(state.hotspotLayer);

    // Core glowing hotspot dot
    const dot = L.circleMarker([hs.latitude, hs.longitude], {
      radius: radius,
      color: "#e6f2ff",
      weight: 1,
      fillColor: color,
      fillOpacity: 0.92,
    }).addTo(state.hotspotLayer);

    dot.bindTooltip(
      `${hs.name} — ${fmtNum(hs.collisions)} collisions (${hs.severe_rate}% KSI)`,
      { direction: "top", offset: [0, -8] }
    );

    dot.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      state.selectedHotspotId = hs.id;
      state.selectedBorough = hs.borough_code;
      renderHotspotList();
      renderBoroughOverlay();
      refreshSummary();
      state.map.flyTo([hs.latitude, hs.longitude], Math.max(state.map.getZoom(), 14), { duration: 0.7 });
      inspectRoadAt(hs.latitude, hs.longitude, true);
    });
  }
}

/* ==========================================================================
   CLICKED ROAD INTELLIGENCE + AI AGENT BRIEFING
   ========================================================================== */
async function inspectRoadAt(lat, lon, switchToAgentRail = true) {
  state.selectedPoint = { lat, lon };

  // Sync simulator coordinates automatically
  const latEl = document.getElementById("in-lat");
  const lonEl = document.getElementById("in-lon");
  if (latEl && lonEl) {
    latEl.value = lat.toFixed(5);
    lonEl.value = lon.toFixed(5);
  }

  // Draw glowing tactical scan ring + crosshair on the clicked road
  state.targetLayer.clearLayers();
  L.circle([lat, lon], {
    radius: 250,
    color: "#5ce1ff",
    weight: 1.5,
    dashArray: "4 4",
    fillColor: "#38bdf8",
    fillOpacity: 0.12,
    interactive: false,
  }).addTo(state.targetLayer);

  const marker = L.circleMarker([lat, lon], {
    radius: 6,
    color: "#ffffff",
    weight: 2,
    fillColor: "#22e5a0",
    fillOpacity: 1,
  }).addTo(state.targetLayer);

  // Keep right rail purely visual; user can open floating drawer or AI Agent page anytime

  document.getElementById("road-coords-tag").textContent = `SCANNING ${lat.toFixed(4)}, ${lon.toFixed(4)} ...`;
  document.getElementById("btn-reset-scope").style.display = "inline";

  try {
    const intel = await fetchJson(`/api/v1/road-intel?lat=${lat}&lon=${lon}&radius_m=250`);
    state.currentRoadIntel = intel;
    renderRoadIntel(intel);

    // Tactical popup right on the clicked road
    const riskTxt = intel.xgb_prediction
      ? `${(intel.xgb_prediction.risk_score * 100).toFixed(1)}% KSI (${intel.xgb_prediction.risk_level})`
      : "Low Incident Zone";

    marker.bindPopup(
      `<div style="min-width:190px;line-height:1.45;">
        <div style="color:#5ce1ff;font-size:10px;letter-spacing:.08em;">ROAD SECTOR · ${intel.search_radius_m}M</div>
        <div style="font-size:13px;font-weight:700;margin:2px 0;">${escapeHtml(intel.road_label)}</div>
        <div style="font-size:11px;color:#8fb1d4;">
          Collisions: <strong style="color:#e6f2ff;">${fmtNum(intel.collisions)}</strong> · Severe: <strong style="color:#f43f5e;">${intel.severe_rate}%</strong><br/>
          XGBoost Risk: <strong style="color:#22e5a0;">${riskTxt}</strong>
        </div>
      </div>`
    ).openPopup();
  } catch (err) {
    console.error("Road intel error:", err);
    document.getElementById("road-coords-tag").textContent = "ROAD LOOKUP FAILED";
  }
}

function renderRoadIntel(intel) {
  const coordsTxt = `SECTOR ${intel.latitude.toFixed(4)}, ${intel.longitude.toFixed(4)} · ${intel.search_radius_m}M`;
  document.getElementById("road-coords-tag").textContent = coordsTxt;
  document.getElementById("road-title").textContent = intel.road_label;
  document.getElementById("active-scope-label").textContent = intel.road_label.toUpperCase();
  document.getElementById("drawer-road-name").textContent = intel.road_label.toUpperCase();

  // Risk pill (shared for compact right rail + full dossier)
  let riskText = "LOW DATA";
  let riskColor = "#22e5a0";
  if (intel.xgb_prediction) {
    const lvl = intel.xgb_prediction.risk_level;
    const pct = (intel.xgb_prediction.risk_score * 100).toFixed(1);
    const colorMap = { Low: "#22e5a0", Moderate: "#38bdf8", High: "#f59e0b", Critical: "#f43f5e" };
    riskColor = colorMap[lvl] || "#38bdf8";
    riskText = `${pct}% · ${lvl.toUpperCase()}`;
  }

  for (const id of ["road-risk-pill", "dossier-risk"]) {
    const el = document.getElementById(id);
    if (el) {
      el.textContent = riskText;
      el.style.color = riskColor;
      el.style.borderColor = riskColor;
    }
  }

  // Compact visual right-rail meta + scannable hazard chips (no text walls!)
  const peak = intel.peak_hours?.[0]?.split("–")[0] || "17:00";
  const metaEl = document.getElementById("compact-road-meta");
  if (metaEl) {
    metaEl.textContent = `${fmtNum(intel.collisions)} collisions · ${intel.severe_rate}% KSI · ${intel.dominant_speed_limit} mph · Peak ${peak}`;
  }

  const chipGrid = document.getElementById("hazard-chip-grid");
  if (chipGrid) {
    chipGrid.innerHTML = (intel.hazard_badges || [])
      .map(
        (b) => `
        <span class="hazard-chip tier-${b.tier}" title="${escapeHtml(b.tip)}">
          <span>${b.icon}</span>
          <span>${escapeHtml(b.label)}</span>
        </span>
      `
      )
      .join("");
  }

  // Sync full-page AI Co-Pilot Dossier
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  setText("dossier-coords", coordsTxt);
  setText("dossier-title", intel.road_label);
  setText("ds-total", fmtNum(intel.collisions));
  setText("ds-severe", `${intel.severe_rate}%`);
  setText("ds-speed", `${intel.dominant_speed_limit} mph`);
  setText("ds-peak", peak);

  const causesEl = document.getElementById("road-causes-list");
  if (causesEl) {
    causesEl.innerHTML = (intel.causes || [])
      .slice(0, 4)
      .map((c) => {
        const col = TIER_COLOR[c.severity] || "#38bdf8";
        return `
          <div class="cause-item">
            <div class="cause-top">
              <span>${escapeHtml(c.title)}</span>
              <span style="color:${col};font-weight:600;">${c.share_pct}%</span>
            </div>
            <div class="cause-bar-track">
              <div class="cause-bar-fill" style="width:${Math.min(100, c.share_pct)}%;background:${col};box-shadow:0 0 6px ${col};"></div>
            </div>
            <div class="cause-detail">${escapeHtml(c.detail)}</div>
          </div>
        `;
      })
      .join("");
  }

  const precEl = document.getElementById("road-precautions-list");
  if (precEl) {
    precEl.innerHTML = (intel.precautions || []).map((p) => `<li>${escapeHtml(p)}</li>`).join("");
  }

  // Sync initial AI briefing into both floating drawer & full-page AI workspace
  for (const id of ["agent-messages", "drawer-messages"]) {
    const box = document.getElementById(id);
    if (box) box.innerHTML = "";
  }
  appendAgentMessage("bot", intel.agent_briefing);
}

/* ==========================================================================
   AI ROAD SAFETY AGENT CHAT (SYNCED BETWEEN FLOATING DRAWER & FULL PAGE)
   ========================================================================== */
function appendAgentMessage(role, text) {
  for (const id of ["agent-messages", "drawer-messages"]) {
    const msgBox = document.getElementById(id);
    if (!msgBox) continue;
    const div = document.createElement("div");
    div.className = `agent-msg ${role}`;
    div.innerHTML = role === "bot" ? formatBotMarkdown(text) : escapeHtml(text);
    msgBox.appendChild(div);
    msgBox.scrollTop = msgBox.scrollHeight;
  }
}

function bindAgentChat() {
  const sendQuestion = async (question, inputEl) => {
    const q = question.trim();
    if (!q) return;
    appendAgentMessage("user", q);
    if (inputEl) inputEl.value = "";

    const modelSel = document.getElementById("ollama-model-select");
    const chosenModel = modelSel?.value || null;
    const thinkingEls = [];
    for (const id of ["agent-messages", "drawer-messages"]) {
      const box = document.getElementById(id);
      if (!box) continue;
      const t = document.createElement("div");
      t.className = "agent-msg bot";
      t.style.opacity = "0.65";
      t.textContent = chosenModel
        ? `Querying Ollama (${chosenModel}) + XGBoost...`
        : "Running XGBoost + STATS19 analysis...";
      box.appendChild(t);
      box.scrollTop = box.scrollHeight;
      thinkingEls.push(t);
    }

    try {
      const res = await fetchJson("/api/v1/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: q,
          latitude: state.selectedPoint?.lat ?? null,
          longitude: state.selectedPoint?.lon ?? null,
          radius_m: 250,
          model: chosenModel,
        }),
      });
      thinkingEls.forEach((el) => el.remove());
      appendAgentMessage("bot", res.reply);
    } catch (err) {
      thinkingEls.forEach((el) => el.remove());
      appendAgentMessage("bot", "Unable to reach the AI Road Safety Agent endpoint right now.");
    }
  };

  const fullForm = document.getElementById("agent-chat-form");
  const fullInput = document.getElementById("agent-input");
  fullForm?.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuestion(fullInput.value, fullInput);
  });

  const drawerForm = document.getElementById("drawer-chat-form");
  const drawerInput = document.getElementById("drawer-input");
  drawerForm?.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuestion(drawerInput.value, drawerInput);
  });

  document.querySelectorAll(".agent-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendQuestion(chip.dataset.q, null));
  });

  // Floating drawer controls
  const drawer = document.getElementById("ai-drawer");
  document.getElementById("btn-toggle-drawer")?.addEventListener("click", () => {
    drawer?.classList.toggle("open");
  });
  document.getElementById("btn-close-drawer")?.addEventListener("click", () => {
    drawer?.classList.remove("open");
  });
}

/* ==========================================================================
   TOP-LEFT FLOATING DBSCAN HOTSPOTS LIST
   ========================================================================== */
function renderHotspotList() {
  const container = document.getElementById("hotspot-list");
  const top = state.hotspots.slice(0, 6);
  container.innerHTML = top
    .map((h) => {
      const isActive = state.selectedHotspotId === h.id;
      return `
        <div class="hotspot-row ${isActive ? "active" : ""}" data-hs-id="${h.id}" data-borough="${h.borough_code}">
          <div class="hotspot-name" title="${escapeHtml(h.name)}">${escapeHtml(h.name)}</div>
          <div class="hotspot-status status-${h.tier}">${escapeHtml(h.status_label)}</div>
          <div class="hotspot-arrow">→</div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".hotspot-row").forEach((row) => {
    row.addEventListener("click", () => {
      const hs = state.hotspots.find((x) => x.id === row.dataset.hsId);
      if (!hs) return;
      state.selectedHotspotId = hs.id;
      state.selectedBorough = hs.borough_code;
      renderHotspotList();
      renderBoroughOverlay();
      refreshSummary();
      if (state.map) {
        state.map.flyTo([hs.latitude, hs.longitude], 15, { duration: 0.75 });
      }
      inspectRoadAt(hs.latitude, hs.longitude, true);
    });
  });
}

/* ==========================================================================
   CITY ANALYTICS RAIL (Radial Ring, Sparklines, Activity, Gauges, Telemetry)
   ========================================================================== */
async function refreshSummary() {
  const params = new URLSearchParams();
  if (state.selectedBorough) {
    params.set("borough", state.selectedBorough);
  } else if (state.selectedYear !== "ALL") {
    params.set("year", state.selectedYear);
  }
  const qs = params.toString() ? `?${params.toString()}` : "";
  state.summary = await fetchJson(`/api/v1/dashboard/summary${qs}`);
  renderAnalytics();
}

function renderAnalytics() {
  if (!state.summary) return;
  const d = state.summary.data;

  document.getElementById("kpi-total").textContent = fmtNum(d.total_collisions);
  document.getElementById("kpi-severe").textContent = fmtNum(d.severe_collisions);

  const totDelta = d.total_delta_pct || 0;
  const totEl = document.getElementById("kpi-total-delta");
  const sevEl = document.getElementById("kpi-severe-delta");

  totEl.textContent = `${Math.abs(totDelta).toFixed(1)}% ${totDelta <= 0 ? "↓" : "↑"}`;
  totEl.className = `kpi-delta ${totDelta <= 0 ? "delta-up" : "delta-down"}`;

  sevEl.textContent = `${d.severe_rate.toFixed(1)}% KSI`;
  sevEl.className = `kpi-delta ${d.severe_rate > 17 ? "delta-down" : "delta-up"}`;

  const spark = d.monthly_sparkline || [];
  renderSparkline("spark-total", spark.map((s) => s.total), "#38bdf8");
  renderSparkline("spark-severe", spark.map((s) => s.severe), "#5ce1ff");

  renderRadialRing(d.distributions?.[state.distMode] || []);
  renderActivityChart(state.activityMode === "hourly" ? d.hourly : d.yearly, state.activityMode);
  renderMiniGauges(d.gauges || []);
  renderTelemetryBar(d);
}

function renderRadialRing(items) {
  const svg = document.getElementById("radial-ring-svg");
  if (!items || items.length === 0) {
    svg.innerHTML = "";
    return;
  }

  const cx = 180;
  const cy = 125;
  const rInner = 46;
  const rOuter = 94;
  const totalPct = items.reduce((s, i) => s + i.pct, 0) || 100;

  let svgHtml = `
    <defs>
      <filter id="ring-glow" x="-40%" y="-40%" width="180%" height="180%">
        <feGaussianBlur stdDeviation="3" result="b" />
        <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
      </filter>
    </defs>
    <circle cx="${cx}" cy="${cy}" r="${rOuter}" fill="rgba(10,32,58,0.22)" stroke="rgba(56,189,248,0.18)" stroke-width="1" />
    <circle cx="${cx}" cy="${cy}" r="${(rInner + rOuter) / 2}" fill="none" stroke="rgba(56,189,248,0.08)" stroke-width="1" />
    <circle cx="${cx}" cy="${cy}" r="${rInner}" fill="rgba(4,14,28,0.9)" stroke="#38bdf8" stroke-width="7.5" filter="url(#ring-glow)" />
  `;

  let angle = -Math.PI / 2;
  items.slice(0, 6).forEach((item) => {
    const sweep = (item.pct / totalPct) * Math.PI * 2;
    const mid = angle + sweep / 2;
    const sx1 = cx + Math.cos(angle) * (rInner + 3);
    const sy1 = cy + Math.sin(angle) * (rInner + 3);
    const sx2 = cx + Math.cos(angle) * (rOuter + 4);
    const sy2 = cy + Math.sin(angle) * (rOuter + 4);
    const mx = cx + Math.cos(angle) * (rInner + 24);
    const my = cy + Math.sin(angle) * (rInner + 24);

    svgHtml += `
      <line x1="${sx1.toFixed(1)}" y1="${sy1.toFixed(1)}" x2="${sx2.toFixed(1)}" y2="${sy2.toFixed(1)}" stroke="rgba(56,189,248,0.38)" stroke-width="1.2" />
      <line x1="${sx1.toFixed(1)}" y1="${sy1.toFixed(1)}" x2="${mx.toFixed(1)}" y2="${my.toFixed(1)}" stroke="#5ce1ff" stroke-width="2.6" />
    `;

    const lx = cx + Math.cos(mid) * (rOuter + 24);
    const ly = cy + Math.sin(mid) * (rOuter + 18);
    const anchor = Math.cos(mid) > 0.25 ? "start" : Math.cos(mid) < -0.25 ? "end" : "middle";
    const shortLbl = item.label.length > 14 ? item.label.slice(0, 13) + "…" : item.label;

    svgHtml += `
      <text x="${lx.toFixed(1)}" y="${(ly - 2).toFixed(1)}" text-anchor="${anchor}" fill="#e6f2ff" font-family="Space Grotesk, sans-serif" font-size="13" font-weight="600">${item.pct}%</text>
      <text x="${lx.toFixed(1)}" y="${(ly + 10).toFixed(1)}" text-anchor="${anchor}" fill="#6e92b8" font-family="JetBrains Mono, monospace" font-size="8.5">${escapeHtml(shortLbl)}</text>
    `;
    angle += sweep;
  });

  svg.innerHTML = svgHtml;
}

function renderSparkline(svgId, values, color) {
  const svg = document.getElementById(svgId);
  if (!values || values.length < 2) {
    svg.innerHTML = "";
    return;
  }
  const W = 160;
  const H = 44;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;

  const pts = values.map((v, i) => [
    (i / (values.length - 1)) * W,
    H - 4 - ((v - min) / range) * (H - 10),
  ]);

  const lineStr = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaStr = `0,${H} ${lineStr} ${W},${H}`;
  const gradId = `grad-${svgId}`;

  svg.innerHTML = `
    <defs>
      <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${color}" stop-opacity="0.32" />
        <stop offset="100%" stop-color="${color}" stop-opacity="0.0" />
      </linearGradient>
    </defs>
    <polygon points="${areaStr}" fill="url(#${gradId})" />
    <polyline points="${lineStr}" fill="none" stroke="${color}" stroke-width="1.35" opacity="0.9" />
  `;
}

function renderActivityChart(series, mode) {
  const svg = document.getElementById("activity-chart-svg");
  if (!series || series.length < 2) {
    svg.innerHTML = "";
    return;
  }

  const W = 360;
  const H = 155;
  const padL = 40;
  const padR = 46;
  const padT = 14;
  const padB = 26;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;

  const vals = series.map((s) => s.total);
  const min = Math.min(...vals) * 0.88;
  const max = Math.max(...vals) * 1.06;
  const range = max - min || 1;

  const pts = series.map((s, i) => ({
    x: padL + (i / (series.length - 1)) * chartW,
    y: padT + chartH - ((s.total - min) / range) * chartH,
    val: s.total,
    label: mode === "hourly" ? s.label : String(s.year),
  }));

  const polyPoints = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1];

  let axisHtml = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + chartH}" stroke="rgba(56,189,248,0.28)" stroke-width="1" />
    <line x1="${padL}" y1="${padT + chartH}" x2="${W - padR + 8}" y2="${padT + chartH}" stroke="rgba(56,189,248,0.28)" stroke-width="1" />
  `;

  for (let i = 0; i <= 3; i++) {
    const v = min + (range * i) / 3;
    const y = padT + chartH - (chartH * i) / 3;
    axisHtml += `
      <text x="${padL - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#6384a8" font-family="JetBrains Mono, monospace" font-size="8.5">${Math.round(v)}</text>
    `;
  }

  const step = Math.max(1, Math.floor((pts.length - 1) / 4));
  for (let i = 0; i < pts.length; i += step) {
    const p = pts[i];
    axisHtml += `<text x="${p.x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#6384a8" font-family="JetBrains Mono, monospace" font-size="8.5">${p.label}</text>`;
  }

  svg.innerHTML = `
    <defs>
      <filter id="mint-glow" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="2.5" result="b" />
        <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
      </filter>
    </defs>
    ${axisHtml}
    <polyline points="${polyPoints}" fill="none" stroke="#22e5a0" stroke-width="1.5" filter="url(#mint-glow)" />
    <line x1="${last.x.toFixed(1)}" y1="${last.y.toFixed(1)}" x2="${(W - padR + 4).toFixed(1)}" y2="${last.y.toFixed(1)}" stroke="#22e5a0" stroke-dasharray="2 2" stroke-width="0.9" />
    <rect x="${W - padR + 4}" y="${(last.y - 9).toFixed(1)}" width="38" height="17" rx="2" fill="#22e5a0" filter="url(#mint-glow)" />
    <text x="${W - padR + 23}" y="${(last.y + 3).toFixed(1)}" text-anchor="middle" fill="#03121e" font-family="JetBrains Mono, monospace" font-size="9" font-weight="700">${last.val}</text>
  `;
}

function renderMiniGauges(gauges) {
  const wrap = document.getElementById("mini-gauges");
  const r = 22;
  const circ = 2 * Math.PI * r;

  wrap.innerHTML = gauges
    .map((g) => {
      const pct = Math.max(0, Math.min(100, Number(g.value || 0)));
      const offset = circ * (1 - pct / 100);
      return `
        <div class="mini-gauge" title="${escapeHtml(g.title)}: ${pct}%">
          <svg viewBox="0 0 58 58">
            <circle cx="29" cy="29" r="${r}" fill="rgba(4,13,26,0.86)" stroke="rgba(56,189,248,0.16)" stroke-width="3.5" />
            <circle cx="29" cy="29" r="${r}" fill="none" stroke="#38bdf8" stroke-width="3.5"
              stroke-linecap="round" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}" />
          </svg>
          <div class="mini-gauge-text">
            <span class="mini-gauge-val">${Math.round(pct)}</span>
            <span class="mini-gauge-lbl">${escapeHtml(g.label)}</span>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderTelemetryBar(d) {
  const bar = document.getElementById("telemetry-bar");
  const items = [
    { label: "Total Records", val: fmtNum(d.total_collisions), pct: Math.min(100, (d.total_collisions / 110585) * 100), color: "#38bdf8" },
    { label: "DBSCAN Clusters", val: String(state.hotspots.length), pct: 74, color: "#38bdf8" },
    { label: "XGBoost AUC", val: (state.health?.test_roc_auc || 0.7049).toFixed(4), pct: 70.5, color: "#5ce1ff" },
    { label: "Severe Rate", val: `${d.severe_rate.toFixed(1)}%`, pct: Math.min(100, d.severe_rate * 3), color: "#22e5a0" },
    { label: "Critical Nodes", val: String(state.hotspots.filter((h) => h.tier === "critical").length), pct: 48, color: "#f59e0b" },
  ];

  bar.innerHTML =
    `<span class="hud-corner-tr"></span><span class="hud-corner-bl"></span>` +
    items
      .map(
        (it) => `
      <div class="tele-item">
        <div class="tele-top">
          <span class="tele-label">${it.label}</span>
          <span class="tele-val">${it.val}</span>
        </div>
        <div class="tele-track">
          <div class="tele-fill" style="width:${it.pct.toFixed(1)}%; background:${it.color}; box-shadow:0 0 8px ${it.color};"></div>
        </div>
      </div>
    `
      )
      .join("");
}

/* ==========================================================================
   LIVE XGBOOST SIMULATOR & MODEL INTEL
   ========================================================================== */
function bindPredictorForm() {
  const hourInput = document.getElementById("in-hour");
  hourInput.addEventListener("input", () => {
    document.getElementById("hour-display").textContent = `${String(hourInput.value).padStart(2, "0")}:00`;
  });

  document.getElementById("predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  const presets = {
    night_moto: {
      lat: 51.515, lon: -0.132, speed: 50, hour: 23,
      road: "Dual carriageway", light: "Darkness - lights unlit",
      weather: "Raining (no high winds)", surface: "Wet or damp",
      day: "Saturday", vehicles: 2, moto: true, bike: false, car: true, heavy: false,
    },
    rush_cycle: {
      lat: 51.504, lon: -0.095, speed: 30, hour: 18,
      road: "Roundabout", light: "Darkness - lights lit",
      weather: "Fine (no high winds)", surface: "Dry",
      day: "Thursday", vehicles: 2, moto: false, bike: true, car: false, heavy: true,
    },
    day_dry: {
      lat: 51.495, lon: -0.145, speed: 20, hour: 13,
      road: "Single carriageway", light: "Daylight",
      weather: "Fine (no high winds)", surface: "Dry",
      day: "Tuesday", vehicles: 2, moto: false, bike: false, car: true, heavy: false,
    },
  };

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.preset];
      if (!p) return;
      document.getElementById("in-lat").value = p.lat;
      document.getElementById("in-lon").value = p.lon;
      document.getElementById("in-speed").value = p.speed;
      document.getElementById("in-hour").value = p.hour;
      document.getElementById("hour-display").textContent = `${String(p.hour).padStart(2, "0")}:00`;
      document.getElementById("in-road").value = p.road;
      document.getElementById("in-light").value = p.light;
      document.getElementById("in-weather").value = p.weather;
      document.getElementById("in-surface").value = p.surface;
      document.getElementById("in-day").value = p.day;
      document.getElementById("in-vehicles").value = p.vehicles;
      document.getElementById("in-moto").checked = p.moto;
      document.getElementById("in-bike").checked = p.bike;
      document.getElementById("in-car").checked = p.car;
      document.getElementById("in-heavy").checked = p.heavy;
      runPrediction();
    });
  });
}

async function runPrediction() {
  const day = document.getElementById("in-day").value;
  const payload = {
    latitude: parseFloat(document.getElementById("in-lat").value),
    longitude: parseFloat(document.getElementById("in-lon").value),
    speed_limit: parseInt(document.getElementById("in-speed").value, 10),
    hour_of_day: parseInt(document.getElementById("in-hour").value, 10),
    month: 11,
    day_of_week: day,
    is_weekend: day === "Saturday" || day === "Sunday",
    road_type: document.getElementById("in-road").value,
    light_condition: document.getElementById("in-light").value,
    weather: document.getElementById("in-weather").value,
    road_surface: document.getElementById("in-surface").value,
    number_of_vehicles: parseInt(document.getElementById("in-vehicles").value, 10),
    has_motorcycle: document.getElementById("in-moto").checked,
    has_bicycle: document.getElementById("in-bike").checked,
    has_car: document.getElementById("in-car").checked,
    has_heavy_vehicle: document.getElementById("in-heavy").checked,
  };

  try {
    const res = await fetchJson("/api/v1/predict-risk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const pct = Math.round(res.risk_score * 1000) / 10;
    const colorMap = { Low: "#22e5a0", Moderate: "#38bdf8", High: "#f59e0b", Critical: "#f43f5e" };
    const color = colorMap[res.risk_level] || "#38bdf8";

    const circ = 2 * Math.PI * 52;
    const arc = document.getElementById("pred-gauge-arc");
    arc.style.stroke = color;
    arc.style.strokeDashoffset = (circ * (1 - Math.min(1, res.risk_score))).toFixed(1);

    document.getElementById("pred-score-pct").textContent = `${pct.toFixed(1)}%`;
    document.getElementById("pred-score-pct").style.color = color;

    const badge = document.getElementById("pred-risk-badge");
    badge.textContent = `${res.risk_level.toUpperCase()} RISK`;
    badge.style.color = color;

    const hsLine = res.nearest_hotspot
      ? `Nearest DBSCAN Hotspot: <strong>${escapeHtml(res.nearest_hotspot.name)}</strong> (${res.nearest_hotspot.distance_km} km, ${res.nearest_hotspot.tier.toUpperCase()})`
      : "Outside primary cluster radius";

    document.getElementById("pred-meta").innerHTML = `
      Relative Risk: <strong style="color:${color}">${res.relative_risk}×</strong> vs London baseline (${(res.baseline_rate * 100).toFixed(1)}%)<br/>
      Hotspot Zone: <strong>${res.is_hotspot_area ? "YES — ACTIVE HOTSPOT" : "NO"}</strong><br/>
      ${hsLine}
    `;

    const maxAbs = Math.max(...res.shap_contributions.map((s) => Math.abs(s.impact)), 0.05);
    document.getElementById("shap-list").innerHTML = res.shap_contributions
      .map((s) => {
        const w = Math.min(100, (Math.abs(s.impact) / maxAbs) * 100);
        const barColor = s.impact >= 0 ? "#f43f5e" : "#22e5a0";
        const sign = s.impact >= 0 ? "+" : "";
        return `
          <div class="shap-row">
            <span style="color:var(--text-primary); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(s.feature)}</span>
            <div class="shap-track">
              <div class="shap-fill" style="width:${w.toFixed(1)}%; background:${barColor}; box-shadow:0 0 8px ${barColor};"></div>
            </div>
            <span style="text-align:right; color:${barColor};">${sign}${s.impact.toFixed(3)}</span>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    console.error("Prediction error:", err);
  }
}

function renderModelIntel() {
  if (!state.modelIntel) return;
  const m = state.modelIntel;

  document.getElementById("benchmark-tbody").innerHTML = m.benchmarks
    .map(
      (b) => `
      <tr class="${b.selected ? "selected-row" : ""}">
        <td>${escapeHtml(b.model)} ${b.selected ? '<span style="color:var(--mint);">★ SELECTED</span>' : ""}</td>
        <td>${b.cv_auc_base.toFixed(4)}</td>
        <td>${b.cv_auc_tuned ? b.cv_auc_tuned.toFixed(4) : "—"}</td>
        <td style="color:${b.selected ? "var(--cyan-bright)" : "inherit"}; font-weight:${b.selected ? "700" : "400"};">${b.test_auc ? b.test_auc.toFixed(4) : "—"}</td>
      </tr>
    `
    )
    .join("");

  document.getElementById("model-meta-box").innerHTML = `
    ACTIVE ARTIFACT: <span style="color:var(--cyan-bright);">artifacts/model.pkl (${escapeHtml(m.selected_model)})</span><br/>
    HYPERPARAMETERS: learning_rate=${m.hyperparameters.learning_rate} · max_depth=${m.hyperparameters.max_depth} · trees=${m.hyperparameters.n_estimators}<br/>
    TRAINING SPLIT: ${fmtNum(m.train_records)} records · HELD-OUT TEST: ${fmtNum(m.test_records)} records<br/>
    HOTSPOT CLUSTERING: Haversine DBSCAN (eps=220m, min_samples=120 · 37 dense clusters)
  `;

  const maxImp = Math.max(...m.top_features.map((f) => f.importance), 0.01);
  document.getElementById("global-importance-list").innerHTML = m.top_features
    .map((f) => {
      const w = (f.importance / maxImp) * 100;
      return `
        <div class="imp-row">
          <span style="color:var(--text-primary); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(f.feature)}</span>
          <div class="imp-track"><div class="imp-fill" style="width:${w.toFixed(1)}%;"></div></div>
          <span style="text-align:right; color:var(--cyan);">${(f.importance * 100).toFixed(1)}%</span>
        </div>
      `;
    })
    .join("");
}

/* ==========================================================================
   NAVIGATION & FILTER CONTROLS
   ========================================================================== */
function switchView(target) {
  state.view = target;
  document.querySelectorAll(".side-btn").forEach((t) => t.classList.toggle("active", t.dataset.view === target));
  document.querySelectorAll(".view-section").forEach((s) => s.classList.toggle("active", s.id === `view-${target}`));
  if (target === "command" && state.map) {
    setTimeout(() => state.map.invalidateSize(), 60);
  }
}

function bindNavigation() {
  document.querySelectorAll(".side-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("btn-open-predictor")?.addEventListener("click", () => switchView("predictor"));
  document.getElementById("btn-expand-agent")?.addEventListener("click", () => {
    document.getElementById("ai-drawer")?.classList.remove("open");
    switchView("agent");
  });
  document.getElementById("btn-pick-on-map")?.addEventListener("click", () => switchView("command"));
}

function bindFilters() {
  document.querySelectorAll("#year-filter-group .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#year-filter-group .pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selectedYear = btn.dataset.year;
      state.selectedBorough = null;
      renderBoroughOverlay();
      refreshSummary();
    });
  });

  document.getElementById("btn-reset-scope").addEventListener("click", () => {
    state.selectedBorough = null;
    state.selectedHotspotId = null;
    state.targetLayer?.clearLayers();
    if (state.map) state.map.flyTo([51.509, -0.118], 11, { duration: 0.7 });
    renderHotspotList();
    renderBoroughOverlay();
    refreshSummary();
    document.getElementById("btn-reset-scope").style.display = "none";
  });

  document.querySelectorAll("#legend-toggles .legend-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tier = btn.dataset.tier;
      if (state.visibleTiers.has(tier)) {
        state.visibleTiers.delete(tier);
        btn.classList.add("dimmed");
      } else {
        state.visibleTiers.add(tier);
        btn.classList.remove("dimmed");
      }
      renderHotspotMarkers();
    });
  });

  document.querySelectorAll("#radial-mode-tabs .mini-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#radial-mode-tabs .mini-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.distMode = btn.dataset.dist;
      renderAnalytics();
    });
  });

  document.querySelectorAll("#activity-mode-tabs .mini-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#activity-mode-tabs .mini-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activityMode = btn.dataset.mode;
      renderAnalytics();
    });
  });
}

document.addEventListener("DOMContentLoaded", init);
