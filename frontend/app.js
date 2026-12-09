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
  // Leaflet objects (Command Map)
  map: null,
  boroughLayer: null,
  hotspotLayer: null,
  targetLayer: null,
  // Safe Route state
  routeMap: null,
  routeLinesLayer: null,
  routePinsLayer: null,
  routeStart: { lat: 51.5007, lon: -0.1246, label: "Westminster, London" },
  routeEnd: { lat: 51.5054, lon: -0.0235, label: "Canary Wharf, London" },
  routeVehicle: "car",
  routePickMode: null, // 'A' or 'B'
  routeResult: null,
  selectedRouteIdx: 0,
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
  bindSafeRouteUI();
  initLeafletMap();

  try {
    const [health, mapData, hotspotsRes, summaryRes, intelRes] = await Promise.all([
      fetchJson("/api/v1/health"),
      fetchJson("/api/v1/map/london"),
      fetchJson("/api/v1/hotspots?limit=60"),
      fetchJson("/api/v1/dashboard/summary"),
      fetchJson("/api/v1/model/metrics"),
    ]);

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

    const svUrl = `https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${intel.latitude},${intel.longitude}`;
    marker.bindPopup(
      `<div style="min-width:195px;line-height:1.45;">
        <div style="color:#5ce1ff;font-size:10px;letter-spacing:.08em;">ROAD SECTOR · ${intel.search_radius_m}M</div>
        <div style="font-size:13px;font-weight:700;margin:2px 0;">${escapeHtml(intel.road_label)}</div>
        <div style="font-size:11px;color:#8fb1d4;">
          Collisions: <strong style="color:#e6f2ff;">${fmtNum(intel.collisions)}</strong> · Severe: <strong style="color:#f43f5e;">${intel.severe_rate}%</strong><br/>
          XGBoost P(KSI): <strong style="color:#22e5a0;">${riskTxt}</strong>
        </div>
        <a href="${svUrl}" target="_blank" rel="noopener noreferrer"
           style="display:inline-block;margin-top:7px;padding:3px 8px;border:1px solid #38bdf8;color:#5ce1ff;font-size:9.5px;text-decoration:none;letter-spacing:.06em;">
          OPEN STREET VIEW ↗
        </a>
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

  let riskText = "LOW DATA";
  let riskColor = "#22e5a0";
  if (intel.xgb_prediction) {
    const lvl = intel.xgb_prediction.risk_level;
    const pct = (intel.xgb_prediction.risk_score * 100).toFixed(1);
    const colorMap = { Low: "#22e5a0", Moderate: "#38bdf8", High: "#f59e0b", Critical: "#f43f5e" };
    riskColor = colorMap[lvl] || "#38bdf8";
    riskText = `${pct}% · ${lvl.toUpperCase()}`;
  }

  const pill = document.getElementById("road-risk-pill");
  if (pill) {
    pill.textContent = riskText;
    pill.style.color = riskColor;
    pill.style.borderColor = riskColor;
  }

  const peak = intel.peak_hours?.[0]?.split("–")[0] || "17:00";
  const metaEl = document.getElementById("compact-road-meta");
  if (metaEl) {
    metaEl.textContent = `${fmtNum(intel.collisions)} cols · ${intel.severe_rate}% KSI · ${intel.dominant_speed_limit} mph · Peak ${peak}`;
  }

  const svBtn = document.getElementById("btn-street-view");
  if (svBtn) {
    svBtn.href = `https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${intel.latitude},${intel.longitude}`;
    svBtn.style.display = "inline-flex";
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
}

/* ==========================================================================
   SAFEST ROUTE FINDER (A -> B) — LEAFLET MAP + OSRM + STATS19 + XGBOOST
   ========================================================================== */
function initRouteMapIfNeeded() {
  if (state.routeMap) {
    setTimeout(() => state.routeMap.invalidateSize(), 60);
    return;
  }
  const map = L.map("route-leaflet-map", {
    center: [51.509, -0.105],
    zoom: 12,
    minZoom: 10,
    maxZoom: 18,
    zoomControl: false,
  });
  L.control.zoom({ position: "topright" }).addTo(map);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap · OSRM · STATS19",
  }).addTo(map);

  state.routeMap = map;
  state.routeLinesLayer = L.layerGroup().addTo(map);
  state.routePinsLayer = L.layerGroup().addTo(map);

  map.on("click", (e) => {
    if (!state.routePickMode) return;
    const { lat, lng } = e.latlng;
    const label = `${lat.toFixed(4)}, ${lng.toFixed(4)}`;
    if (state.routePickMode === "A") {
      state.routeStart = { lat, lon: lng, label };
      document.getElementById("route-start-q").value = label;
    } else {
      state.routeEnd = { lat, lon: lng, label };
      document.getElementById("route-end-q").value = label;
    }
    state.routePickMode = null;
    document.getElementById("btn-pick-a")?.classList.remove("active");
    document.getElementById("btn-pick-b")?.classList.remove("active");
    computeAndRenderSafeRoute();
  });

  computeAndRenderSafeRoute();
}

function bindSafeRouteUI() {
  const presets = {
    westminster_canary: {
      start: { lat: 51.5007, lon: -0.1246, label: "Westminster, London" },
      end: { lat: 51.5054, lon: -0.0235, label: "Canary Wharf, London" },
    },
    camden_brixton: {
      start: { lat: 51.539, lon: -0.1426, label: "Camden Town, London" },
      end: { lat: 51.4613, lon: -0.1156, label: "Brixton, London" },
    },
    paddington_stratford: {
      start: { lat: 51.5154, lon: -0.1755, label: "Paddington, London" },
      end: { lat: 51.5416, lon: -0.0033, label: "Stratford, London" },
    },
  };

  document.querySelectorAll(".route-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.rp];
      if (!p) return;
      state.routeStart = { ...p.start };
      state.routeEnd = { ...p.end };
      document.getElementById("route-start-q").value = p.start.label;
      document.getElementById("route-end-q").value = p.end.label;
      computeAndRenderSafeRoute();
    });
  });

  document.querySelectorAll("#route-vehicle-group .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#route-vehicle-group .pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.routeVehicle = btn.dataset.veh;
    });
  });

  document.getElementById("btn-pick-a")?.addEventListener("click", (e) => {
    state.routePickMode = state.routePickMode === "A" ? null : "A";
    e.currentTarget.classList.toggle("active", state.routePickMode === "A");
    document.getElementById("btn-pick-b")?.classList.remove("active");
    document.getElementById("route-status-line").textContent =
      state.routePickMode === "A" ? "Click anywhere on the London map to place Origin (A)." : "Ready.";
  });

  document.getElementById("btn-pick-b")?.addEventListener("click", (e) => {
    state.routePickMode = state.routePickMode === "B" ? null : "B";
    e.currentTarget.classList.toggle("active", state.routePickMode === "B");
    document.getElementById("btn-pick-a")?.classList.remove("active");
    document.getElementById("route-status-line").textContent =
      state.routePickMode === "B" ? "Click anywhere on the London map to place Destination (B)." : "Ready.";
  });

  document.getElementById("btn-find-route")?.addEventListener("click", async () => {
    const startTxt = document.getElementById("route-start-q").value.trim();
    const endTxt = document.getElementById("route-end-q").value.trim();
    const statusEl = document.getElementById("route-status-line");

    if (startTxt && startTxt !== state.routeStart.label) {
      statusEl.textContent = `Locating "${startTxt}"...`;
      const g = await fetchJson(`/api/v1/geocode?q=${encodeURIComponent(startTxt)}`).catch(() => ({ results: [] }));
      if (g.results?.length) {
        state.routeStart = { lat: g.results[0].latitude, lon: g.results[0].longitude, label: startTxt };
      }
    }
    if (endTxt && endTxt !== state.routeEnd.label) {
      statusEl.textContent = `Locating "${endTxt}"...`;
      const g = await fetchJson(`/api/v1/geocode?q=${encodeURIComponent(endTxt)}`).catch(() => ({ results: [] }));
      if (g.results?.length) {
        state.routeEnd = { lat: g.results[0].latitude, lon: g.results[0].longitude, label: endTxt };
      }
    }
    computeAndRenderSafeRoute();
  });
}

async function computeAndRenderSafeRoute() {
  const statusEl = document.getElementById("route-status-line");
  statusEl.textContent = "Computing alternative routes & scoring against 110,585 STATS19 collisions + XGBoost...";

  try {
    const res = await fetchJson("/api/v1/safe-route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_lat: state.routeStart.lat,
        start_lon: state.routeStart.lon,
        end_lat: state.routeEnd.lat,
        end_lon: state.routeEnd.lon,
        vehicle_mode: state.routeVehicle,
        is_night: document.getElementById("route-night")?.checked || false,
        is_rain: document.getElementById("route-rain")?.checked || false,
      }),
    });

    state.routeResult = res;
    state.selectedRouteIdx = 0;

    const redTxt =
      res.risk_reduction_pct > 0
        ? `Safest route cuts corridor risk by ${res.risk_reduction_pct}% vs. riskiest option.`
        : `Evaluated ${res.route_count} London corridor(s) with STATS19 + XGBoost.`;
    statusEl.textContent = redTxt;

    renderRouteCardsAndMap();
  } catch (err) {
    console.error("Safe route error:", err);
    statusEl.textContent = "Could not compute routes right now. Try another London origin/destination.";
  }
}

function renderRouteCardsAndMap() {
  const res = state.routeResult;
  if (!res || !res.routes?.length) return;

  const cardsEl = document.getElementById("route-cards");
  cardsEl.innerHTML = res.routes
    .map((r, idx) => {
      const cls = r.is_safest ? "safest" : idx === res.routes.length - 1 ? "risky" : "balanced";
      const col = r.is_safest ? "#22e5a0" : idx === res.routes.length - 1 ? "#f43f5e" : "#f59e0b";
      return `
        <div class="route-card ${cls} ${state.selectedRouteIdx === idx ? "active" : ""}" data-ridx="${idx}">
          <div class="route-card-top">
            <span class="route-badge" style="color:${col};">#${r.rank} ${escapeHtml(r.label)}</span>
            <span class="route-score-pill" style="color:${col};">RISK ${r.risk_score}</span>
          </div>
          <div class="route-card-stats">
            <span>${r.distance_km} km · ${r.duration_min} min</span>
            <span>${fmtNum(r.collisions_along_route)} cols · ${r.hotspots_crossed.length} HS</span>
          </div>
        </div>
      `;
    })
    .join("");

  cardsEl.querySelectorAll(".route-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedRouteIdx = parseInt(card.dataset.ridx, 10);
      renderRouteCardsAndMap();
    });
  });

  const activeRoute = res.routes[state.selectedRouteIdx] || res.routes[0];
  document.getElementById("route-hazard-chips").innerHTML = (activeRoute.hazards || [])
    .map((h) => `<span class="hazard-chip tier-${h.tier}"><span>${h.icon}</span><span>${escapeHtml(h.label)}</span></span>`)
    .join("");

  // Draw polylines & pins on Route Map
  if (!state.routeMap) return;
  state.routeLinesLayer.clearLayers();
  state.routePinsLayer.clearLayers();

  const boundsPts = [];
  // Draw non-selected routes first, selected route on top
  res.routes.forEach((r, idx) => {
    const isSel = idx === state.selectedRouteIdx;
    const col = r.is_safest ? "#22e5a0" : idx === res.routes.length - 1 ? "#f43f5e" : "#f59e0b";
    boundsPts.push(...r.coordinates);

    const line = L.polyline(r.coordinates, {
      color: col,
      weight: isSel ? 5.5 : 3.2,
      opacity: isSel ? 0.95 : 0.45,
      dashArray: r.is_safest ? null : "7 6",
    }).addTo(state.routeLinesLayer);

    line.on("click", () => {
      state.selectedRouteIdx = idx;
      renderRouteCardsAndMap();
    });
    if (isSel) line.bringToFront();
  });

  // Crossed DBSCAN hotspots along selected route
  (activeRoute.hotspots_crossed || []).forEach((hs) => {
    L.circleMarker([hs.latitude, hs.longitude], {
      radius: 6,
      color: "#ffffff",
      weight: 1,
      fillColor: TIER_COLOR[hs.tier] || "#f59e0b",
      fillOpacity: 0.9,
    })
      .bindTooltip(`Hotspot: ${hs.name} (${fmtNum(hs.collisions)} collisions)`)
      .addTo(state.routePinsLayer);
  });

  // Origin A & Destination B pins
  L.circleMarker([res.origin.latitude, res.origin.longitude], {
    radius: 8, color: "#03101e", weight: 2, fillColor: "#22e5a0", fillOpacity: 1,
  }).bindTooltip("A · Origin").addTo(state.routePinsLayer);

  L.circleMarker([res.destination.latitude, res.destination.longitude], {
    radius: 8, color: "#03101e", weight: 2, fillColor: "#5ce1ff", fillOpacity: 1,
  }).bindTooltip("B · Destination").addTo(state.routePinsLayer);

  if (boundsPts.length) {
    state.routeMap.fitBounds(boundsPts, { padding: [44, 44] });
  }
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

function shortenDistLabel(label) {
  const map = {
    "Single carriageway": "Single Rd",
    "Dual carriageway": "Dual Rd",
    "One way street": "One-Way",
    "Darkness - lights lit": "Dark (Lit)",
    "Darkness - lighting unknown": "Dark (Unk)",
    "Darkness - lights unlit": "Dark (Unlit)",
    "Darkness - no lighting": "No Lights",
    "Fine (no high winds)": "Fine",
    "Raining (no high winds)": "Raining",
    "Fine + high winds": "Fine/Wind",
    "Raining + high winds": "Rain/Wind",
    "Snowing (no high winds)": "Snowing",
    "Fog or mist": "Fog/Mist",
  };
  if (map[label]) return map[label];
  return label.length > 11 ? label.slice(0, 10) + "…" : label;
}

function renderRadialRing(items) {
  const svg = document.getElementById("radial-ring-svg");
  if (!items || items.length === 0) {
    svg.innerHTML = "";
    return;
  }

  // Group tiny slices into "Other" so at most 5 clean slices are rendered
  const filtered = [];
  let otherPct = 0;
  items.forEach((it, idx) => {
    if (idx < 4 && it.pct >= 3.0) {
      filtered.push({ label: shortenDistLabel(it.label), fullLabel: it.label, pct: it.pct });
    } else {
      otherPct += it.pct;
    }
  });
  if (otherPct >= 0.5) {
    filtered.push({ label: "Other", fullLabel: "Other categories", pct: Math.round(otherPct * 10) / 10 });
  }

  const cx = 180;
  const cy = 112;
  const rInner = 37;
  const rOuter = 70;
  const totalPct = filtered.reduce((s, i) => s + i.pct, 0) || 100;

  let svgHtml = `
    <defs>
      <filter id="ring-glow" x="-40%" y="-40%" width="180%" height="180%">
        <feGaussianBlur stdDeviation="2.8" result="b" />
        <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
      </filter>
    </defs>
    <circle cx="${cx}" cy="${cy}" r="${rOuter}" fill="rgba(10,32,58,0.22)" stroke="rgba(56,189,248,0.18)" stroke-width="1" />
    <circle cx="${cx}" cy="${cy}" r="${(rInner + rOuter) / 2}" fill="none" stroke="rgba(56,189,248,0.08)" stroke-width="1" />
    <circle cx="${cx}" cy="${cy}" r="${rInner}" fill="rgba(4,14,28,0.9)" stroke="#38bdf8" stroke-width="6.5" filter="url(#ring-glow)" />
  `;

  // Compute raw slice geometry & label anchors
  let angle = -Math.PI / 2;
  const leftLabels = [];
  const rightLabels = [];

  filtered.forEach((item) => {
    const sweep = (item.pct / totalPct) * Math.PI * 2;
    const mid = angle + sweep / 2;

    const sx1 = cx + Math.cos(angle) * (rInner + 3);
    const sy1 = cy + Math.sin(angle) * (rInner + 3);
    const sx2 = cx + Math.cos(angle) * (rOuter + 3);
    const sy2 = cy + Math.sin(angle) * (rOuter + 3);
    const mx = cx + Math.cos(angle) * (rInner + 18);
    const my = cy + Math.sin(angle) * (rInner + 18);

    svgHtml += `
      <line x1="${sx1.toFixed(1)}" y1="${sy1.toFixed(1)}" x2="${sx2.toFixed(1)}" y2="${sy2.toFixed(1)}" stroke="rgba(56,189,248,0.38)" stroke-width="1.2" />
      <line x1="${sx1.toFixed(1)}" y1="${sy1.toFixed(1)}" x2="${mx.toFixed(1)}" y2="${my.toFixed(1)}" stroke="#5ce1ff" stroke-width="2.4" />
    `;

    const edgeX = cx + Math.cos(mid) * (rOuter + 3);
    const edgeY = cy + Math.sin(mid) * (rOuter + 3);
    const rawY = cy + Math.sin(mid) * (rOuter + 24);
    const isRight = Math.cos(mid) >= 0;
    const entry = { item, edgeX, edgeY, y: Math.max(24, Math.min(200, rawY)), isRight };
    if (isRight) rightLabels.push(entry);
    else leftLabels.push(entry);

    angle += sweep;
  });

  // Enforce minimum vertical gap on each side so labels never overlap
  const deconflict = (arr) => {
    arr.sort((a, b) => a.y - b.y);
    const minGap = 32;
    for (let i = 1; i < arr.length; i++) {
      if (arr[i].y - arr[i - 1].y < minGap) {
        arr[i].y = arr[i - 1].y + minGap;
      }
    }
    // Pull back inside bottom bound if pushed too low
    if (arr.length && arr[arr.length - 1].y > 204) {
      let overflow = arr[arr.length - 1].y - 204;
      for (let i = arr.length - 1; i >= 0; i--) {
        arr[i].y = Math.max(20 + i * 28, arr[i].y - overflow);
      }
    }
  };
  deconflict(rightLabels);
  deconflict(leftLabels);

  [...rightLabels, ...leftLabels].forEach((entry) => {
    const labelX = entry.isRight ? 278 : 82;
    const elbowX = entry.isRight ? 266 : 94;
    const anchor = entry.isRight ? "start" : "end";

    svgHtml += `
      <g>
        <title>${escapeHtml(entry.item.fullLabel)}: ${entry.item.pct}%</title>
        <polyline points="${entry.edgeX.toFixed(1)},${entry.edgeY.toFixed(1)} ${elbowX},${entry.y.toFixed(1)} ${entry.isRight ? elbowX + 8 : elbowX - 8},${entry.y.toFixed(1)}"
          fill="none" stroke="rgba(56,189,248,0.45)" stroke-width="0.9" />
        <circle cx="${entry.edgeX.toFixed(1)}" cy="${entry.edgeY.toFixed(1)}" r="2" fill="#5ce1ff" />
        <text x="${labelX}" y="${(entry.y - 1).toFixed(1)}" text-anchor="${anchor}" fill="#e6f2ff" font-family="Space Grotesk, sans-serif" font-size="12" font-weight="600">${entry.item.pct}%</text>
        <text x="${labelX}" y="${(entry.y + 10).toFixed(1)}" text-anchor="${anchor}" fill="#7fa4c9" font-family="JetBrains Mono, monospace" font-size="8.5">${escapeHtml(entry.item.label)}</text>
      </g>
    `;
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

  document.getElementById("benchmark-tbody").innerHTML = (m.benchmarks || [])
    .map(
      (b) => `
      <tr class="${b.selected ? "selected-row" : ""}">
        <td>${escapeHtml(b.model)} ${b.selected ? '<span style="color:var(--mint);">★</span>' : ""}</td>
        <td>${b.cv_auc_tuned ? b.cv_auc_tuned.toFixed(4) : b.cv_auc_base.toFixed(4)}</td>
        <td style="color:${b.selected ? "var(--cyan-bright)" : "inherit"}; font-weight:${b.selected ? "700" : "400"};">${b.test_auc ? b.test_auc.toFixed(4) : "—"}</td>
        <td>${b.test_pr_auc ? b.test_pr_auc.toFixed(4) : "—"}</td>
        <td>${b.test_brier ? b.test_brier.toFixed(4) : "—"}</td>
      </tr>
    `
    )
    .join("");

  const brierNote =
    m.test_brier_raw && m.test_brier_calibrated
      ? `${m.test_brier_calibrated.toFixed(4)} (raw ${m.test_brier_raw.toFixed(4)})`
      : "—";

  document.getElementById("model-meta-box").innerHTML = `
    TARGET: <span style="color:var(--cyan-bright);">Conditional Severity P(KSI | collision occurred)</span> — STATS19 records reported collisions only, not crash likelihood per trip.<br/>
    SPLIT: ${escapeHtml(m.split_strategy || "Temporal (2021–2024 → 2025)")} (${fmtNum(m.train_records)} train / ${fmtNum(m.test_records)} test · KSI prevalence ${((m.test_ksi_prevalence || 0.164) * 100).toFixed(1)}%)<br/>
    FEATURES: Raw GPS/OSGR coordinates <strong>excluded</strong> from ML training so TreeSHAP reflects road, lighting, weather, speed &amp; VRU causes.<br/>
    CALIBRATION: ${escapeHtml(m.calibration_method || "Isotonic Regression")} · 2025 Brier Score: ${brierNote}<br/>
    EXPOSURE CAVEAT: Map hotspots &amp; Safe Route reflect historical collision concentration (unadjusted for DfT AADF traffic volume).
  `;

  const maxImp = Math.max(...(m.top_features || []).map((f) => f.importance), 0.01);
  document.getElementById("global-importance-list").innerHTML = (m.top_features || [])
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
  if (target === "route") {
    setTimeout(() => initRouteMapIfNeeded(), 60);
  }
}

function bindNavigation() {
  document.querySelectorAll(".side-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("btn-open-predictor")?.addEventListener("click", () => switchView("predictor"));
}

function bindFilters() {
  document.querySelectorAll("#year-filter-group .pill-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll("#year-filter-group .pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selectedYear = btn.dataset.year;
      state.selectedBorough = null;
      state.selectedHotspotId = null;

      const yrParam = state.selectedYear !== "ALL" ? `&year=${state.selectedYear}` : "";
      const [hsRes] = await Promise.all([
        fetchJson(`/api/v1/hotspots?limit=60${yrParam}`),
        refreshSummary(),
      ]);
      state.hotspots = hsRes.hotspots || [];
      renderHotspotList();
      renderBoroughOverlay();
      renderHotspotMarkers();
      renderTelemetryBar(state.summary.data);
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
