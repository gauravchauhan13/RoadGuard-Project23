/**
 * RoadGuard Municipal Assessment Dashboard
 * Frontend Application Controller
 */

let currentTab = 'overview';
let leafletMap = null;
let mapMarkersLayer = null;
let mapRouteLayer = null;

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initImageAnalysisForm();
    initVideoAnalysisForm();
    initFilters();
    loadDashboardData();
});

// Navigation Handling
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const tabName = item.getAttribute('data-tab');
            switchTab(tabName);
        });
    });

    document.getElementById('btn-refresh-data')?.addEventListener('click', () => {
        loadDashboardData();
    });

    document.getElementById('btn-quick-inspect')?.addEventListener('click', () => {
        switchTab('analyze-image');
    });
}

function switchTab(tabName) {
    currentTab = tabName;
    document.querySelectorAll('.nav-item').forEach(el => {
        el.classList.toggle('active', el.getAttribute('data-tab') === tabName);
    });

    document.querySelectorAll('.tab-pane').forEach(pane => {
        pane.classList.remove('active');
    });

    const activePane = document.getElementById(`pane-${tabName}`);
    if (activePane) {
        activePane.classList.add('active');
    }

    const titleEl = document.getElementById('current-view-title');
    if (titleEl) {
        const titleMap = {
            'overview': 'Overview',
            'analyze-image': 'Still Image Assessment',
            'analyze-video': 'Video Stream & GPS Telemetry',
            'map-view': 'Municipal Locations Map',
            'maintenance': 'Work Orders Queue',
            'analytics': 'Pavement Analytics',
            'history': 'Session Archive',
            'governance': 'Operational Limits & Boundaries'
        };
        titleEl.textContent = titleMap[tabName] || 'Dashboard';
    }

    if (tabName === 'map-view') {
        setTimeout(initOrRefreshMap, 200);
    }
}

// Data Fetching & Dashboard Hydration
async function loadDashboardData() {
    try {
        await Promise.all([
            fetchStatistics(),
            fetchRecentSessions(),
            fetchWorkOrders(),
            fetchAnalytics()
        ]);
    } catch (err) {
        console.error("Failed to load dashboard data:", err);
    }
}

async function fetchStatistics() {
    const res = await fetch('/api/statistics');
    if (!res.ok) return;
    const stats = await res.json();

    document.getElementById('stat-total-events').textContent = stats.total_unique_events || 0;
    document.getElementById('stat-critical-events').textContent = stats.priority_breakdown?.CRITICAL || 0;
    document.getElementById('pill-crit-count').textContent = stats.priority_breakdown?.CRITICAL || 0;
    document.getElementById('stat-potholes').textContent = stats.class_breakdown?.D40_Pothole || 0;
    document.getElementById('stat-avg-severity').textContent = (stats.average_severity || 0.0).toFixed(1);
}

async function fetchRecentSessions() {
    const res = await fetch('/api/sessions?limit=10');
    if (!res.ok) return;
    const sessions = await res.json();

    const listContainer = document.getElementById('overview-session-list');
    const historyTbody = document.querySelector('#table-history-sessions tbody');

    if (listContainer) listContainer.innerHTML = '';
    if (historyTbody) historyTbody.innerHTML = '';

    if (!sessions || sessions.length === 0) {
        if (listContainer) listContainer.innerHTML = '<div class="text-center text-muted py-4">No inspection sessions yet.</div>';
        if (historyTbody) historyTbody.innerHTML = '<tr><td colspan="8" class="text-center text-muted">No sessions recorded.</td></tr>';
        return;
    }

    sessions.forEach(s => {
        // Overview List Item
        if (listContainer) {
            const item = document.createElement('div');
            item.className = 'session-item py-2 border-b';
            item.style.borderBottom = '1px solid #F1F5F9';
            item.style.padding = '10px 0';
            item.innerHTML = `
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="font-size:13px; color:#0F172A;">${s.media_name}</strong>
                        <div style="font-size:11px; color:#94A3B8;">${s.created_at?.slice(0, 19).replace('T', ' ')} · ${s.media_type.toUpperCase()}</div>
                    </div>
                    <span class="badge ${s.critical_count > 0 ? 'badge-danger' : 'badge-subtle'}">${s.unique_defects} Defects</span>
                </div>
            `;
            listContainer.appendChild(item);
        }

        // History Table Row
        if (historyTbody) {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td><strong>${s.session_id}</strong></td>
                <td>${s.created_at?.slice(0, 19).replace('T', ' ')}</td>
                <td><span class="badge badge-subtle">${s.media_type}</span></td>
                <td>${s.sampled_frames} / ${s.total_frames}</td>
                <td>${s.unique_defects}</td>
                <td><span class="${s.critical_count > 0 ? 'text-danger font-bold' : ''}">${s.critical_count}</span></td>
                <td>${s.avg_severity}</td>
                <td>
                    ${s.json_report_path ? `<a href="${s.json_report_path}" target="_blank" class="btn btn-sm btn-subtle" style="margin-right:4px;">JSON</a>` : ''}
                    ${s.csv_report_path ? `<a href="${s.csv_report_path}" target="_blank" class="btn btn-sm btn-subtle">CSV</a>` : ''}
                </td>
            `;
            historyTbody.appendChild(row);
        }
    });
}

async function fetchWorkOrders() {
    const res = await fetch('/api/events?limit=100');
    if (!res.ok) return;
    const events = await res.json();

    populateWorkOrdersTable('table-overview-priority', events.slice(0, 5));
    populateWorkOrdersTable('table-full-work-orders', events, true);
}

function populateWorkOrdersTable(tableId, events, showActions = false) {
    const tbody = document.querySelector(`#${tableId} tbody`);
    if (!tbody) return;
    tbody.innerHTML = '';

    if (!events || events.length === 0) {
        tbody.innerHTML = `<tr><td colspan="${showActions ? 9 : 7}" class="text-center text-muted">No road defect work orders active.</td></tr>`;
        return;
    }

    events.forEach(e => {
        const row = document.createElement('tr');
        const prioBadge = getPriorityBadge(e.priority_string);
        const coords = (e.latitude && e.longitude) 
            ? `${e.latitude.toFixed(5)}, ${e.longitude.toFixed(5)}`
            : '<span class="text-muted">Ungeotagged</span>';

        const isVerified = e.verification_state === 'VERIFIED_BORDERLINE';
        const verifiedBadge = isVerified ? `<span class="badge badge-success" title="${e.verification_rule || 'RC2 Rule'}">Verified</span> ` : '';

        if (!showActions) {
            row.innerHTML = `
                <td><strong>${e.event_id}</strong></td>
                <td><span class="badge badge-subtle">${e.class_code}</span> ${verifiedBadge}${e.damage_class}</td>
                <td><strong>${e.peak_severity}</strong></td>
                <td>${prioBadge}</td>
                <td>${e.observation_count} frames</td>
                <td>${coords}</td>
                <td><span class="badge badge-accent">${e.work_order_status}</span></td>
            `;
        } else {
            row.innerHTML = `
                <td><strong>${e.event_id}</strong></td>
                <td><span class="badge badge-subtle">${e.class_code}</span> ${verifiedBadge}${e.damage_class}</td>
                <td><strong>${e.peak_severity}</strong></td>
                <td>${prioBadge}</td>
                <td>${(e.max_confidence * 100).toFixed(1)}%</td>
                <td>${e.observation_count}</td>
                <td>${coords}</td>
                <td><span class="badge badge-accent" id="status-badge-${e.event_id}">${e.work_order_status}</span></td>
                <td>
                    <select class="form-control select-sm" style="width: auto; display: inline-block;" onchange="updateEventStatus('${e.event_id}', this.value)">
                        <option value="PENDING" ${e.work_order_status === 'PENDING' ? 'selected' : ''}>Pending</option>
                        <option value="SCHEDULED" ${e.work_order_status === 'SCHEDULED' ? 'selected' : ''}>Scheduled</option>
                        <option value="DISPATCHED" ${e.work_order_status === 'DISPATCHED' ? 'selected' : ''}>Dispatched</option>
                        <option value="COMPLETED" ${e.work_order_status === 'COMPLETED' ? 'selected' : ''}>Completed</option>
                    </select>
                </td>
            `;
        }
        tbody.appendChild(row);
    });
}

function getPriorityBadge(prio) {
    switch (prio) {
        case 'CRITICAL': return '<span class="badge badge-danger">CRITICAL</span>';
        case 'HIGH': return '<span class="badge badge-warning">HIGH</span>';
        case 'MEDIUM': return '<span class="badge badge-info">MEDIUM</span>';
        case 'LOW': return '<span class="badge badge-subtle">LOW</span>';
        default: return `<span class="badge badge-subtle">${prio}</span>`;
    }
}

async function updateEventStatus(eventId, newStatus) {
    const formData = new FormData();
    formData.append('status', newStatus);

    const res = await fetch(`/api/events/${eventId}/status`, {
        method: 'POST',
        body: formData
    });

    if (res.ok) {
        const badge = document.getElementById(`status-badge-${eventId}`);
        if (badge) badge.textContent = newStatus;
    }
}

async function fetchAnalytics() {
    const res = await fetch('/api/statistics');
    if (!res.ok) return;
    const stats = await res.json();

    // Render Class Distribution Bars
    const classContainer = document.getElementById('analytics-class-bars');
    if (classContainer && stats.class_breakdown) {
        classContainer.innerHTML = '';
        const total = stats.total_unique_events || 1;
        const classes = [
            { label: 'D40 — Potholes', count: stats.class_breakdown.D40_Pothole, class: 'fill-danger' },
            { label: 'D20 — Alligator Fatigue Cracking', count: stats.class_breakdown.D20_Alligator, class: 'fill-warning' },
            { label: 'D00 — Longitudinal Cracking', count: stats.class_breakdown.D00_Longitudinal, class: 'fill-info' },
            { label: 'D10 — Transverse Cracking', count: stats.class_breakdown.D10_Transverse, class: '' }
        ];

        classes.forEach(c => {
            const pct = Math.round((c.count / total) * 100);
            const row = document.createElement('div');
            row.className = 'bar-row';
            row.innerHTML = `
                <div class="bar-labels">
                    <span>${c.label}</span>
                    <span><strong>${c.count}</strong> (${pct}%)</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill ${c.class}" style="width: ${pct}%"></div>
                </div>
            `;
            classContainer.appendChild(row);
        });
    }

    // Render Priority Breakdown Bars
    const prioContainer = document.getElementById('analytics-priority-bars');
    if (prioContainer && stats.priority_breakdown) {
        prioContainer.innerHTML = '';
        const total = stats.total_unique_events || 1;
        const priorities = [
            { label: 'CRITICAL', count: stats.priority_breakdown.CRITICAL, class: 'fill-danger' },
            { label: 'HIGH', count: stats.priority_breakdown.HIGH, class: 'fill-warning' },
            { label: 'MEDIUM', count: stats.priority_breakdown.MEDIUM, class: 'fill-info' },
            { label: 'LOW', count: stats.priority_breakdown.LOW, class: '' }
        ];

        priorities.forEach(p => {
            const pct = Math.round((p.count / total) * 100);
            const row = document.createElement('div');
            row.className = 'bar-row';
            row.innerHTML = `
                <div class="bar-labels">
                    <span>${p.label} Priority</span>
                    <span><strong>${p.count}</strong> (${pct}%)</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill ${p.class}" style="width: ${pct}%"></div>
                </div>
            `;
            prioContainer.appendChild(row);
        });
    }
}

// Image Analysis Handlers
function initImageAnalysisForm() {
    const dropZone = document.getElementById('image-drop-zone');
    const fileInput = document.getElementById('input-image-file');
    const filePill = document.getElementById('selected-file-info');
    const fileNameEl = document.getElementById('selected-file-name');
    const clearBtn = document.getElementById('btn-clear-image');
    const confSlider = document.getElementById('input-conf-threshold');
    const confLabel = document.getElementById('conf-val-label');
    const resetConfBtn = document.getElementById('btn-reset-conf-image');
    const form = document.getElementById('form-image-analyze');

    confSlider?.addEventListener('input', () => {
        confLabel.textContent = parseFloat(confSlider.value).toFixed(2);
    });

    resetConfBtn?.addEventListener('click', () => {
        if (confSlider) {
            confSlider.value = "0.20";
            confLabel.textContent = "0.20";
        }
    });

    dropZone?.addEventListener('click', () => fileInput?.click());
    dropZone?.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    dropZone?.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone?.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            handleFileSelected(fileInput.files[0]);
        }
    });

    fileInput?.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFileSelected(fileInput.files[0]);
        }
    });

    clearBtn?.addEventListener('click', () => {
        fileInput.value = '';
        filePill.style.display = 'none';
        dropZone.style.display = 'flex';
    });

    // Explicit User Action: Use Current Location for Still Image Coordinates
    const useCurrentLocBtn = document.getElementById('btn-use-current-loc');
    useCurrentLocBtn?.addEventListener('click', () => {
        useCurrentLocBtn.disabled = true;
        useCurrentLocBtn.textContent = 'Locating...';
        requestDeviceLocation(false, (loc) => {
            useCurrentLocBtn.disabled = false;
            useCurrentLocBtn.innerHTML = `
                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:middle; margin-right:3px;"><circle cx="12" cy="12" r="10"></circle><circle cx="12" cy="12" r="3"></circle></svg>
                Use Current Location
            `;
            if (loc) {
                const latInput = document.getElementById('input-lat');
                const lonInput = document.getElementById('input-lon');
                if (latInput) latInput.value = loc.lat.toFixed(6);
                if (lonInput) lonInput.value = loc.lon.toFixed(6);
            } else {
                alert('Device location is unavailable or permission was denied. Please enter coordinates manually.');
            }
        });
    });

    function handleFileSelected(file) {
        fileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        filePill.style.display = 'flex';
        dropZone.style.display = 'none';
    }

    form?.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!fileInput.files || fileInput.files.length === 0) {
            alert('Please select or drop an image file.');
            return;
        }

        const submitBtn = document.getElementById('btn-submit-image');
        submitBtn.disabled = true;
        submitBtn.textContent = 'Running C++ Assessment Engine...';

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        formData.append('conf_threshold', confSlider.value);
        const lat = document.getElementById('input-lat')?.value;
        const lon = document.getElementById('input-lon')?.value;
        if (lat) formData.append('latitude', lat);
        if (lon) formData.append('longitude', lon);

        try {
            const res = await fetch('/api/analyze/image', {
                method: 'POST',
                body: formData
            });

            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || 'Inference failed');
            }

            const data = await res.json();
            renderImageResults(data);
            await loadDashboardData();
        } catch (err) {
            alert(`Analysis Error: ${err.message}`);
        } finally {
            submitBtn.disabled = false;
            submitBtn.textContent = 'Execute Pipeline Analysis';
        }
    });
}

function renderImageResults(data) {
    const emptyState = document.getElementById('image-empty-state');
    const previewWrapper = document.getElementById('preview-wrapper');
    const imgEl = document.getElementById('annotated-image-element');
    const statusText = document.getElementById('result-status-text');
    const badges = document.getElementById('result-badges');
    const routerBadge = document.getElementById('badge-router-specialist');
    const latencyBadge = document.getElementById('badge-total-latency');
    const cardsList = document.getElementById('image-defect-cards');

    emptyState.style.display = 'none';
    previewWrapper.style.display = 'flex';
    imgEl.src = data.session.annotated_path + `?t=${Date.now()}`;

    statusText.textContent = `Completed · ${data.damage_events.length} defect(s) detected`;
    badges.style.display = 'flex';

    const rawReport = data.raw_report || {};
    const summary = rawReport.summary || {};
    routerBadge.textContent = `Router: ${summary.router_selection || 'E01'}`;
    latencyBadge.textContent = `Latency: ${(summary.latencies_ms?.total || 0).toFixed(0)} ms`;

    // Render defect cards
    cardsList.style.display = 'flex';
    cardsList.innerHTML = '';

    (rawReport.events || []).forEach((ev, idx) => {
        const card = document.createElement('div');
        card.className = 'defect-card';
        const prioBadge = getPriorityBadge(ev.maintenance_priority?.category || 'LOW');
        
        const isPothole = (ev.damage_class === 'D40' || ev.class_code === 'D40' || ev.detected_class_code === 'D40' || ev.final_class_code === 'D40' || (ev.damage_name && ev.damage_name.toLowerCase().includes('pothole')));

        let segDisplayHtml = '';
        if (isPothole) {
            const relArea = ev.bounding_box?.relative_image_area;
            const footprintStr = (relArea !== undefined && relArea !== null)
                ? ` · <strong>Footprint Proxy:</strong> ${(relArea * 100).toFixed(2)}%`
                : '';
            segDisplayHtml = `<strong>Crack Segmentation:</strong> Not Applicable (Pothole Cavity)${footprintStr}`;
        } else {
            let crackAreaStr = '0% (0 px)';
            if (ev.segmentation) {
                if (ev.segmentation.status === 'NOT_APPLICABLE_POTHOLE') {
                    crackAreaStr = 'Not Applicable (Pothole Cavity)';
                } else if (ev.segmentation.affected_pixels > 0) {
                    crackAreaStr = `${(ev.segmentation.affected_area_ratio * 100).toFixed(2)}% (${ev.segmentation.affected_pixels} px)`;
                }
            }
            segDisplayHtml = `<strong>U-Net Crack Area:</strong> ${crackAreaStr}`;
        }

        const clsConf = ev.classification?.confidence !== undefined
            ? (ev.classification.confidence * 100).toFixed(1) + '%'
            : (ev.detection_confidence ? (ev.detection_confidence * 100).toFixed(1) + '%' : 'N/A');

        const isVerified = (ev.verification && ev.verification.state === 'VERIFIED_BORDERLINE') || ev.verification_state === 'VERIFIED_BORDERLINE';
        const vBadge = isVerified ? '<span class="badge badge-success" style="font-size:10px; margin-left:4px;">VERIFIED</span>' : '';
        const detConf = ev.verification?.detector_confidence || ev.detection_confidence;
        const detConfStr = detConf ? ` · <strong>Det Conf:</strong> ${(detConf * 100).toFixed(1)}%` : '';

        card.innerHTML = `
            <div class="defect-card-info">
                <h4>#${idx+1} [${ev.damage_class}] ${ev.damage_name} ${vBadge}· ${prioBadge}</h4>
                <p>
                    <strong>Severity:</strong> ${ev.severity?.score} (${ev.severity?.category}) · 
                    <strong>GoogLeNet Conf:</strong> ${clsConf}${detConfStr} · 
                    ${segDisplayHtml}
                </p>
                <p style="font-size: 11px; color:#64748B; margin-top:4px;">
                    ${ev.maintenance_priority?.rationale}
                </p>
            </div>
            <div class="defect-card-score">
                <span class="metric-pill pill-lime">${ev.severity?.score} / 100</span>
            </div>
        `;
        cardsList.appendChild(card);
    });
}

// Video Analysis Handlers
let videoProgressInterval = null;
let lastVideoResultData = null;

function startVideoProgressPolling(sessionId, onComplete, onError) {
    const container = document.getElementById('video-progress-container');
    const statusEl = document.getElementById('video-progress-status');
    const pctEl = document.getElementById('video-progress-pct');
    const barEl = document.getElementById('video-progress-bar');
    const framesEl = document.getElementById('video-progress-frames');
    const fpsEl = document.getElementById('video-progress-fps');
    const etaEl = document.getElementById('video-progress-eta');
    const eventsEl = document.getElementById('video-progress-events');

    if (container) container.style.display = 'block';
    if (barEl) barEl.style.width = '0%';
    if (pctEl) pctEl.textContent = '0%';
    if (statusEl) statusEl.textContent = 'Initializing in-memory ONNX models...';
    if (framesEl) framesEl.textContent = 'Frame: 0 / 0';
    if (fpsEl) fpsEl.textContent = 'Speed: -- FPS';
    if (etaEl) etaEl.textContent = 'ETA: -- s';
    if (eventsEl) eventsEl.textContent = 'Unique Events: 0';

    if (videoProgressInterval) {
        clearInterval(videoProgressInterval);
        videoProgressInterval = null;
    }

    videoProgressInterval = setInterval(async () => {
        try {
            const res = await fetch(`/api/video/progress/${sessionId}`);
            if (!res.ok) return;
            const p = await res.json();
            if (!p) return;

            const pct = (typeof p.percent === 'number') ? p.percent.toFixed(1) : (p.percent || '0.0');
            if (barEl) barEl.style.width = `${pct}%`;
            if (pctEl) pctEl.textContent = `${pct}%`;

            let phaseLabel = 'Analyzing Video';
            if (p.phase === 'INITIALIZING_MODELS') phaseLabel = 'Initializing In-Memory Models';
            else if (p.phase === 'ANALYZING_FRAMES') phaseLabel = `Analyzing Frame ${p.processed_analysis_frames || 0}/${p.total_analysis_frames || 0}`;
            else if (p.phase === 'TRACKING') phaseLabel = 'Multi-Frame Defect Tracking';
            else if (p.phase === 'ENCODING_VIDEO') phaseLabel = 'Encoding Annotated H.264 Video';
            else if (p.phase === 'PERSISTING_RESULTS') phaseLabel = 'Persisting Results & Reports';
            else if (p.status === 'COMPLETED') phaseLabel = 'Analysis Complete';
            else if (p.status === 'FAILED') phaseLabel = 'Analysis Failed';

            if (statusEl) statusEl.textContent = `${phaseLabel} (${pct}%)`;

            const curFrames = p.processed_analysis_frames || p.current_frame || 0;
            const totFrames = p.total_analysis_frames || p.total_frames || 0;
            if (framesEl) framesEl.textContent = `Frame: ${curFrames} / ${totFrames}`;
            if (fpsEl) fpsEl.textContent = `Speed: ${p.effective_fps || p.fps || 0} FPS`;
            if (etaEl) etaEl.textContent = `ETA: ${p.eta_s || 0} s`;
            if (eventsEl) eventsEl.textContent = `Unique Events: ${p.unique_events || 0}`;

            if (p.status === 'COMPLETED') {
                clearInterval(videoProgressInterval);
                videoProgressInterval = null;
                if (barEl) barEl.style.width = '100%';
                if (pctEl) pctEl.textContent = '100%';
                if (statusEl) statusEl.textContent = 'Analysis Complete (100%)';
                if (onComplete && p.result) {
                    onComplete(p.result);
                }
            } else if (p.status === 'FAILED') {
                clearInterval(videoProgressInterval);
                videoProgressInterval = null;
                if (statusEl) statusEl.textContent = `Analysis Failed: ${p.error || 'Unknown error'}`;
                if (onError) onError(p.error || 'Video analysis failed');
            }
        } catch (e) {
            console.error('Progress poll error:', e);
        }
    }, 300);
}

function stopVideoProgressPolling() {
    if (videoProgressInterval) {
        clearInterval(videoProgressInterval);
        videoProgressInterval = null;
    }
}

function initVideoAnalysisForm() {
    const form = document.getElementById('form-video-analyze');
    const fpsSlider = document.getElementById('input-analysis-fps');
    const fpsLabel = document.getElementById('fps-val-label');
    const videoConfSlider = document.getElementById('input-video-conf-threshold');
    const videoConfLabel = document.getElementById('video-conf-val-label');
    const resetVideoConfBtn = document.getElementById('btn-reset-conf-video');
    const demoBtn = document.getElementById('btn-load-demo-video');
    const diagCheckbox = document.getElementById('chk-diagnostic-overlay');

    fpsSlider?.addEventListener('input', () => {
        fpsLabel.textContent = `${parseFloat(fpsSlider.value).toFixed(1)} FPS`;
    });

    videoConfSlider?.addEventListener('input', () => {
        videoConfLabel.textContent = parseFloat(videoConfSlider.value).toFixed(2);
    });

    resetVideoConfBtn?.addEventListener('click', () => {
        if (videoConfSlider) {
            videoConfSlider.value = "0.20";
            videoConfLabel.textContent = "0.20";
        }
    });

    diagCheckbox?.addEventListener('change', () => {
        if (lastVideoResultData) {
            renderVideoResults(lastVideoResultData);
        }
    });

    demoBtn?.addEventListener('click', async () => {
        demoBtn.disabled = true;
        demoBtn.textContent = 'Processing Demo Sequence...';

        const routingSelect = document.getElementById('select-routing-mode');
        const formData = new FormData();
        formData.append('analysis_fps', fpsSlider ? fpsSlider.value : '2.0');
        formData.append('conf_threshold', videoConfSlider ? videoConfSlider.value : '0.20');
        formData.append('routing_mode', routingSelect ? routingSelect.value : 'benchmark');
        formData.append('async_mode', 'true');

        try {
            const res = await fetch('/api/analyze/demo-video', {
                method: 'POST',
                body: formData
            });

            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.detail || 'Demo video execution failed');
            }

            const initData = await res.json();
            const sid = initData.session_id;

            startVideoProgressPolling(
                sid,
                async (resultData) => {
                    lastVideoResultData = resultData;
                    renderVideoResults(resultData);
                    await loadDashboardData();
                    demoBtn.disabled = false;
                    demoBtn.textContent = 'Load Synthetic Demo Fixture';
                },
                (errMsg) => {
                    alert(`Demo Execution Error: ${errMsg}`);
                    demoBtn.disabled = false;
                    demoBtn.textContent = 'Load Synthetic Demo Fixture';
                }
            );
        } catch (err) {
            stopVideoProgressPolling();
            alert(`Demo Execution Error: ${err.message}`);
            demoBtn.disabled = false;
            demoBtn.textContent = 'Load Synthetic Demo Fixture';
        }
    });

    form?.addEventListener('submit', async (e) => {
        e.preventDefault();
        const videoInput = document.getElementById('input-video-file');
        const gpsInput = document.getElementById('input-gps-file');

        if (!videoInput.files || videoInput.files.length === 0) {
            alert('Please select an MP4 or AVI video file.');
            return;
        }

        const submitBtn = document.getElementById('btn-submit-video');
        submitBtn.disabled = true;
        submitBtn.textContent = 'Ingesting & Tracking Video...';

        const routingSelect = document.getElementById('select-routing-mode');
        const formData = new FormData();
        formData.append('video_file', videoInput.files[0]);
        if (gpsInput.files.length > 0) {
            formData.append('gps_file', gpsInput.files[0]);
        }
        formData.append('analysis_fps', fpsSlider ? fpsSlider.value : '2.0');
        formData.append('conf_threshold', videoConfSlider ? videoConfSlider.value : '0.20');
        formData.append('routing_mode', routingSelect ? routingSelect.value : 'benchmark');
        formData.append('async_mode', 'true');

        try {
            const res = await fetch('/api/analyze/video', {
                method: 'POST',
                body: formData
            });

            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.detail || 'Video processing failed');
            }

            const initData = await res.json();
            const sid = initData.session_id;

            startVideoProgressPolling(
                sid,
                async (resultData) => {
                    lastVideoResultData = resultData;
                    renderVideoResults(resultData);
                    await loadDashboardData();
                    submitBtn.disabled = false;
                    submitBtn.textContent = 'Run Temporal Video Pipeline';
                },
                (errMsg) => {
                    alert(`Video Error: ${errMsg}`);
                    submitBtn.disabled = false;
                    submitBtn.textContent = 'Run Temporal Video Pipeline';
                }
            );
        } catch (err) {
            stopVideoProgressPolling();
            alert(`Video Error: ${err.message}`);
            submitBtn.disabled = false;
            submitBtn.textContent = 'Run Temporal Video Pipeline';
        }
    });
}

async function runDemoVideoProcess() {
    // Refresh sessions to pick up demo video session
    await loadDashboardData();
    const res = await fetch('/api/sessions?limit=1');
    const sessions = await res.json();
    if (sessions && sessions.length > 0 && sessions[0].media_type === 'video') {
        const detailRes = await fetch(`/api/sessions/${sessions[0].session_id}`);
        const data = await detailRes.json();
        renderVideoResults({
            session: data.session,
            unique_damage_events: data.damage_events
        });
    }
}

function renderVideoResults(data) {
    const emptyState = document.getElementById('video-empty-state');
    const videoEl = document.getElementById('annotated-video-element');
    const tracksContainer = document.getElementById('video-tracks-container');
    const tbody = document.querySelector('#table-video-tracks tbody');
    const toolbar = document.getElementById('video-playback-toolbar');
    const errorBox = document.getElementById('video-playback-error');
    const btnDownload = document.getElementById('btn-download-annotated-video');
    const btnOpen = document.getElementById('btn-open-annotated-video');
    const metaDuration = document.getElementById('video-meta-duration');
    const metaFps = document.getElementById('video-meta-fps');
    const metaCodec = document.getElementById('video-meta-codec');

    emptyState.style.display = 'none';
    if (errorBox) errorBox.style.display = 'none';

    // Explicit browser-accessible URL
    const videoUrl = data.annotated_video_url || (data.session && (data.session.annotated_video_url || data.session.annotated_path)) || '';
    const fullVideoUrl = `${videoUrl}?t=${Date.now()}`;

    // Configure playback elements
    videoEl.style.display = 'block';
    videoEl.src = fullVideoUrl;

    if (toolbar) toolbar.style.display = 'flex';
    if (btnDownload) {
        btnDownload.href = videoUrl;
        btnDownload.setAttribute('download', videoUrl.split('/').pop() || 'annotated_video.mp4');
    }
    if (btnOpen) {
        btnOpen.href = videoUrl;
    }

    // Video metadata & error listeners
    videoEl.onloadedmetadata = () => {
        if (errorBox) errorBox.style.display = 'none';
        const dur = videoEl.duration ? `${videoEl.duration.toFixed(1)}s` : (data.video_metadata?.duration_s ? `${data.video_metadata.duration_s}s` : '--');
        if (metaDuration) metaDuration.textContent = `Duration: ${dur}`;
        if (metaFps) metaFps.textContent = `${data.video_metadata?.fps || 24.0} FPS`;
        if (metaCodec) metaCodec.textContent = `Codec: ${data.video_metadata?.codec || 'H.264/AVC'}`;
    };

    videoEl.onerror = () => {
        if (errorBox) {
            errorBox.style.display = 'block';
            const errText = document.getElementById('video-error-text');
            if (errText) {
                errText.textContent = `Analysis completed, but inline browser playback failed. The H.264 artifact is ready — please use "Download" or "Open in New Tab" above.`;
            }
        }
    };

    videoEl.load();

    // Populate deduplicated tracks table
    tracksContainer.style.display = 'block';
    tbody.innerHTML = '';

    const subtitleEl = document.getElementById('video-result-subtitle');
    const diagCheckbox = document.getElementById('chk-diagnostic-overlay');
    const isDiag = diagCheckbox && diagCheckbox.checked;
    const timing = data.timing || {};

    if (subtitleEl) {
        if (isDiag) {
            subtitleEl.innerHTML = `<strong>Diagnostic Active:</strong> ${data.session?.total_raw_detections || 0} raw detections &rarr; ${events.length} tracked survivors (NMS IoU 0.70) · Inference: ${timing.inference_duration_s || '--'}s @ ${timing.effective_fps || '--'} FPS`;
        } else {
            subtitleEl.textContent = 'Annotated stream with telemetry HUD overlay';
        }
    }

    const events = data.damage_events || data.unique_damage_events || [];
    events.forEach(t => {
        const row = document.createElement('tr');
        const prioBadge = getPriorityBadge(t.priority_string);
        const coords = (t.latitude && t.longitude)
            ? `${t.latitude.toFixed(5)}, ${t.longitude.toFixed(5)}`
            : 'Simulated N/A';

        const isVerified = t.verification_state === 'VERIFIED_BORDERLINE';
        const vBadge = isVerified ? '<span class="badge badge-success" style="font-size:10px; margin-left:4px;">VERIFIED</span> ' : '';

        row.innerHTML = `
            <td><strong>${t.track_id || t.event_id}</strong></td>
            <td><span class="badge badge-subtle">${t.class_code}</span> ${vBadge}${t.damage_class}</td>
            <td>${t.observation_count} frames</td>
            <td>${((t.max_confidence || 0) * 100).toFixed(1)}%</td>
            <td><strong>${t.peak_severity}</strong></td>
            <td>${prioBadge}</td>
            <td>${coords}</td>
        `;
        tbody.appendChild(row);
    });
}

// ============================================================================
// Leaflet Map & Browser Geolocation Integration
// ============================================================================
let userDeviceLocation = null;
let userLocationMarker = null;
let userLocationCircle = null;
let hasRequestedInitialLocation = false;

function requestDeviceLocation(centerMapOnSuccess = false, callback = null) {
    const statusBanner = document.getElementById('map-location-status');

    if (!navigator.geolocation) {
        if (statusBanner) {
            statusBanner.textContent = "Geolocation is not supported by this browser. Showing analysis locations.";
            statusBanner.style.display = "block";
        }
        if (callback) callback(null);
        return;
    }

    navigator.geolocation.getCurrentPosition(
        (position) => {
            const lat = position.coords.latitude;
            const lon = position.coords.longitude;
            const acc = position.coords.accuracy || 10.0;

            userDeviceLocation = { lat, lon, accuracy: acc };

            if (statusBanner) {
                statusBanner.style.display = "none";
            }

            renderDeviceLocationMarker(centerMapOnSuccess);
            if (callback) callback(userDeviceLocation);
        },
        (error) => {
            console.warn("Browser geolocation not available:", error.message);
            if (statusBanner) {
                statusBanner.textContent = "Device location unavailable. Showing analysis locations.";
                statusBanner.style.display = "block";
            }
            if (callback) callback(null);
        },
        {
            enableHighAccuracy: true,
            timeout: 10000,
            maximumAge: 60000
        }
    );
}

function renderDeviceLocationMarker(centerMap = false) {
    if (!leafletMap || !userDeviceLocation) return;

    if (userLocationMarker) leafletMap.removeLayer(userLocationMarker);
    if (userLocationCircle) leafletMap.removeLayer(userLocationCircle);

    // Accuracy halo
    userLocationCircle = L.circle([userDeviceLocation.lat, userDeviceLocation.lon], {
        radius: Math.min(500, Math.max(10, userDeviceLocation.accuracy)),
        color: '#2563EB',
        fillColor: '#3B82F6',
        fillOpacity: 0.12,
        weight: 1
    }).addTo(leafletMap);

    // Visually distinct non-pothole device pin (Clean pulsing blue circle)
    userLocationMarker = L.circleMarker([userDeviceLocation.lat, userDeviceLocation.lon], {
        radius: 9,
        fillColor: '#2563EB',
        color: '#FFFFFF',
        weight: 3,
        opacity: 1,
        fillOpacity: 1
    }).addTo(leafletMap);

    userLocationMarker.bindPopup(`
        <div style="font-family: 'Plus Jakarta Sans', sans-serif;">
            <div style="display:flex; align-items:center; gap:6px; margin-bottom:4px;">
                <span style="width:8px; height:8px; background:#2563EB; border-radius:50%; display:inline-block;"></span>
                <strong style="color:#1E40AF; font-size:13px;">Your Current Location</strong>
            </div>
            <div style="font-size:11.5px; color:#64748B;">
                Coordinates: ${userDeviceLocation.lat.toFixed(5)}, ${userDeviceLocation.lon.toFixed(5)}<br>
                Device accuracy: ±${Math.round(userDeviceLocation.accuracy)} m
            </div>
            <div style="font-size:10.5px; color:#94A3B8; margin-top:4px;">
                (UI convenience marker only; not written to defect records)
            </div>
        </div>
    `);

    if (centerMap) {
        leafletMap.setView([userDeviceLocation.lat, userDeviceLocation.lon], 15);
    }
}

function initOrRefreshMap() {
    if (!leafletMap) {
        // Fallback center: San Francisco Civic Center
        leafletMap = L.map('municipal-leaflet-map').setView([37.7749, -122.4194], 14);
        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            maxZoom: 19,
            attribution: '© OpenStreetMap contributors'
        }).addTo(leafletMap);

        mapMarkersLayer = L.layerGroup().addTo(leafletMap);
        mapRouteLayer = L.layerGroup().addTo(leafletMap);

        // Bind My Location button
        document.getElementById('btn-my-location')?.addEventListener('click', () => {
            requestDeviceLocation(true);
        });
    }

    loadMapMarkers();
}

async function loadMapMarkers() {
    if (!mapMarkersLayer || !mapRouteLayer) return;
    mapMarkersLayer.clearLayers();
    mapRouteLayer.clearLayers();

    const res = await fetch('/api/events?limit=200');
    if (!res.ok) return;
    const events = await res.json();

    const points = [];

    events.forEach(e => {
        if (!e.latitude || !e.longitude) return;
        points.push([e.latitude, e.longitude]);

        // Marker color by priority
        let markerColor = '#3B82F6';
        if (e.priority_string === 'CRITICAL') markerColor = '#EF4444';
        else if (e.priority_string === 'HIGH') markerColor = '#F59E0B';

        const circleMarker = L.circleMarker([e.latitude, e.longitude], {
            radius: 8,
            fillColor: markerColor,
            color: '#FFFFFF',
            weight: 2,
            opacity: 1,
            fillOpacity: 0.85
        });

        circleMarker.bindPopup(`
            <div style="font-family: 'Plus Jakarta Sans', sans-serif;">
                <h4 style="font-size:13px; font-weight:700; margin-bottom:4px;">${e.event_id}</h4>
                <div style="font-size:12px; margin-bottom:4px;">
                    <strong>${e.class_code}</strong>: ${e.damage_class}
                </div>
                <div style="font-size:11.5px; color:#475569;">
                    <strong>Severity:</strong> ${e.peak_severity} / 100<br>
                    <strong>Priority:</strong> ${e.priority_string}<br>
                    <strong>Confidence:</strong> ${(e.max_confidence * 100).toFixed(1)}%<br>
                    <strong>Status:</strong> ${e.work_order_status}
                </div>
            </div>
        `);

        mapMarkersLayer.addLayer(circleMarker);
    });

    // MAP CENTERING PRIORITY ORDER:
    // Priority 1: If legitimate GPS-tagged DamageEvents exist -> Fit bounds to those events
    if (points.length > 0) {
        leafletMap.fitBounds(L.latLngBounds(points).pad(0.2));
        // Optionally request device location in background to display marker if granted, without overriding bounds
        if (!hasRequestedInitialLocation) {
            hasRequestedInitialLocation = true;
            requestDeviceLocation(false);
        }
    } 
    // Priority 2: If device location is available -> Center on device location
    else if (userDeviceLocation) {
        leafletMap.setView([userDeviceLocation.lat, userDeviceLocation.lon], 15);
    } 
    // Priority 3: Fallback center while requesting device location once
    else {
        if (!hasRequestedInitialLocation) {
            hasRequestedInitialLocation = true;
            requestDeviceLocation(true);
        }
    }
}

// Filters
function initFilters() {
    const statusFilter = document.getElementById('filter-work-order-status');
    statusFilter?.addEventListener('change', async () => {
        const filterVal = statusFilter.value;
        const res = await fetch('/api/events?limit=200');
        if (!res.ok) return;
        let events = await res.json();
        if (filterVal !== 'ALL') {
            events = events.filter(e => e.work_order_status === filterVal);
        }
        populateWorkOrdersTable('table-full-work-orders', events, true);
    });
}
