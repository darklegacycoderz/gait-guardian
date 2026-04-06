/**
 * Gait Guardian - Web Demo Frontend
 * Handles video upload, model selection, prediction requests, and result display.
 */

// ─── DOM Elements ────────────────────────────────────────────────────────────
const dropZone = document.getElementById("dropZone");
const videoInput = document.getElementById("videoInput");
const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const clearFile = document.getElementById("clearFile");
const predictBtn = document.getElementById("predictBtn");
const compareBtn = document.getElementById("compareBtn");
const loadingSection = document.getElementById("loadingSection");
const loadingText = document.getElementById("loadingText");
const resultSection = document.getElementById("resultSection");
const comparisonSection = document.getElementById("comparisonSection");
const modelCards = document.querySelectorAll(".model-card");

let selectedFile = null;

// ─── Chart Instances (for cleanup) ──────────────────────────────────────────
let severityDoughnutChart = null;
let compBinaryChart = null;
let compSeverityChart = null;

// ─── File Upload Handling ────────────────────────────────────────────────────
dropZone.addEventListener("click", () => videoInput.click());

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("video/")) {
        handleFileSelect(file);
    }
});

videoInput.addEventListener("change", (e) => {
    if (e.target.files[0]) {
        handleFileSelect(e.target.files[0]);
    }
});

clearFile.addEventListener("click", () => {
    selectedFile = null;
    fileInfo.style.display = "none";
    dropZone.style.display = "block";
    predictBtn.disabled = true;
    compareBtn.disabled = true;
    videoInput.value = "";
});

function handleFileSelect(file) {
    selectedFile = file;
    fileName.textContent = `${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)`;
    fileInfo.style.display = "flex";
    dropZone.style.display = "none";
    predictBtn.disabled = false;
    compareBtn.disabled = false;
}

// ─── Model Selection ─────────────────────────────────────────────────────────
modelCards.forEach(card => {
    card.addEventListener("click", () => {
        modelCards.forEach(c => c.classList.remove("selected"));
        card.classList.add("selected");
        card.querySelector("input").checked = true;
    });
});

// ─── Predict Single Model ────────────────────────────────────────────────────
predictBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    const model = document.querySelector('input[name="model"]:checked').value;
    showLoading(`Analyzing with ${model}...`);

    const formData = new FormData();
    formData.append("video", selectedFile);
    formData.append("model", model);

    try {
        const resp = await fetch("/predict", { method: "POST", body: formData });
        const data = await resp.json();

        if (data.error) {
            alert("Error: " + data.error);
            hideLoading();
            return;
        }

        displayResult(data);
    } catch (err) {
        alert("Request failed: " + err.message);
    }

    hideLoading();
});

// ─── Compare All Models ──────────────────────────────────────────────────────
compareBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    showLoading("Running all 6 models...");

    const formData = new FormData();
    formData.append("video", selectedFile);

    try {
        const resp = await fetch("/predict_all", { method: "POST", body: formData });
        const data = await resp.json();

        if (data.error) {
            alert("Error: " + data.error);
            hideLoading();
            return;
        }

        displayComparison(data);
    } catch (err) {
        alert("Request failed: " + err.message);
    }

    hideLoading();
});

// ─── Loading State ───────────────────────────────────────────────────────────
function showLoading(text) {
    loadingText.textContent = text;
    loadingSection.style.display = "block";
    resultSection.style.display = "none";
    comparisonSection.style.display = "none";
    predictBtn.disabled = true;
    compareBtn.disabled = true;
}

function hideLoading() {
    loadingSection.style.display = "none";
    predictBtn.disabled = false;
    compareBtn.disabled = false;
}

// ─── Chart Helper Functions ──────────────────────────────────────────────────
function destroyChart(chart) {
    if (chart) { chart.destroy(); }
    return null;
}

const SEVERITY_COLORS = ['#43A047', '#F57C00', '#C62828'];
const SEVERITY_BG     = ['rgba(67,160,71,0.85)', 'rgba(245,124,0,0.85)', 'rgba(198,40,40,0.85)'];
const SEVERITY_LABELS = ['Normal', 'Mild-Moderate', 'Significant-Severe'];

const MODEL_COLORS = {
    'BiLSTM': '#2196F3', '1D-CNN': '#FF5722', 'MLP': '#4CAF50',
    'random_forest': '#FF9800', 'xgboost': '#9C27B0', 'svm': '#795548'
};

function createSeverityDoughnut(canvasId, probabilities, predictedLabel, calibratedProbs) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;

    const labels = Object.keys(probabilities);
    const rawData = Object.values(probabilities).map(v => +(v * 100).toFixed(1));

    const datasets = [{
        data: rawData,
        backgroundColor: SEVERITY_BG,
        borderColor: SEVERITY_COLORS,
        borderWidth: 2,
        hoverBorderWidth: 3,
        label: 'Raw'
    }];

    if (calibratedProbs) {
        const calLabels = Object.keys(calibratedProbs);
        const calData = Object.values(calibratedProbs).map(v => +(v * 100).toFixed(1));
        datasets.push({
            data: calData,
            backgroundColor: SEVERITY_BG.map(c => c.replace('0.85', '0.45')),
            borderColor: SEVERITY_COLORS,
            borderWidth: 1,
            borderDash: [4, 4],
            hoverBorderWidth: 2,
            label: 'Calibrated'
        });
    }

    return new Chart(ctx, {
        type: 'doughnut',
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            cutout: '55%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { padding: 16, usePointStyle: true, pointStyle: 'circle', font: { size: 12 } }
                },
                tooltip: {
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed}%`
                    }
                }
            }
        },
        plugins: [{
            id: 'centerText',
            afterDraw(chart) {
                const { ctx: c, width, height } = chart;
                c.save();
                c.textAlign = 'center';
                c.textBaseline = 'middle';
                const cx = width / 2;
                const cy = height / 2 - 8;
                c.font = 'bold 14px "Segoe UI", system-ui, sans-serif';
                c.fillStyle = '#333';
                c.fillText(predictedLabel, cx, cy);
                c.font = '11px "Segoe UI", system-ui, sans-serif';
                c.fillStyle = '#888';
                c.fillText('Predicted', cx, cy + 18);
                c.restore();
            }
        }]
    });
}

function createCompBinaryChart(canvasId, results) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;

    const models = results.filter(r => !r.error).map(r => r.model);
    const rawConfs = results.filter(r => !r.error).map(r => +(r.binary.confidence * 100).toFixed(1));
    const bgColors = models.map(m => MODEL_COLORS[m] || '#999');

    const datasets = [{
        label: 'Raw Confidence',
        data: rawConfs,
        backgroundColor: bgColors.map(c => c + 'CC'),
        borderColor: bgColors,
        borderWidth: 2,
        borderRadius: 6
    }];

    const hasCal = results.some(r => r.is_calibrated && r.binary.calibrated_confidence !== undefined);
    if (hasCal) {
        const calConfs = results.filter(r => !r.error).map(r =>
            r.is_calibrated && r.binary.calibrated_confidence !== undefined
                ? +(r.binary.calibrated_confidence * 100).toFixed(1) : null
        );
        datasets.push({
            label: 'Calibrated Confidence',
            data: calConfs,
            backgroundColor: bgColors.map(c => c + '55'),
            borderColor: bgColors,
            borderWidth: 2,
            borderDash: [5, 3],
            borderRadius: 6
        });
    }

    return new Chart(ctx, {
        type: 'bar',
        data: { labels: models, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: 'Confidence (%)', font: { size: 12 } },
                    ticks: { callback: v => v + '%' }
                },
                x: { ticks: { font: { size: 11 } } }
            },
            plugins: {
                legend: {
                    display: hasCal,
                    position: 'top',
                    labels: { usePointStyle: true, pointStyle: 'rectRounded', font: { size: 11 } }
                },
                tooltip: {
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}%` }
                },
                subtitle: {
                    display: hasCal,
                    text: 'Calibrated confidence is adjusted so the % reflects true prediction accuracy',
                    font: { size: 10, style: 'italic' },
                    color: '#7B1FA2',
                    padding: { bottom: 8 }
                }
            }
        }
    });
}

function createCompSeverityChart(canvasId, results) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;

    const validResults = results.filter(r => !r.error);
    const models = validResults.map(r => r.model);

    // Build 3 datasets, one per severity class
    const datasets = SEVERITY_LABELS.map((label, i) => ({
        label,
        data: validResults.map(r => {
            const probs = Object.values(r.severity.probabilities);
            return +(probs[i] * 100).toFixed(1);
        }),
        backgroundColor: SEVERITY_BG[i],
        borderColor: SEVERITY_COLORS[i],
        borderWidth: 1,
        borderRadius: 4
    }));

    return new Chart(ctx, {
        type: 'bar',
        data: { labels: models, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                x: { stacked: true, ticks: { font: { size: 11 } } },
                y: {
                    stacked: true,
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: 'Probability (%)', font: { size: 12 } },
                    ticks: { callback: v => v + '%' }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { usePointStyle: true, pointStyle: 'rectRounded', font: { size: 11 } }
                },
                tooltip: {
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}%` }
                }
            }
        }
    });
}

// ─── Display Single Result ───────────────────────────────────────────────────
function displayResult(data) {
    resultSection.style.display = "block";
    comparisonSection.style.display = "none";

    // Meta info
    document.getElementById("resultVideo").textContent = `Video: ${data.video_name}`;
    document.getElementById("resultModel").textContent = `Model: ${data.model}`;
    document.getElementById("resultTime").textContent = `Inference: ${data.inference_time_ms}ms`;
    document.getElementById("resultFrames").textContent = `Frames: ${data.total_frames}`;

    // Ground truth display
    const gtContainer = document.getElementById("groundTruthInfo");
    if (gtContainer) {
        if (data.ground_truth) {
            const gt = data.ground_truth;
            let gtHTML = `<div class="ground-truth-box">
                <div class="gt-title">Ground Truth (from label_parameters_abnormal.xlsx)</div>
                <div class="gt-row"><span class="gt-label">Gait Label:</span>
                    <span class="gt-value ${gt.binary_label === 'Abnormal' ? 'abnormal' : 'normal'}">${gt.binary_label || 'N/A'}</span>
                    <span style="font-size:0.8rem; color:#666; margin-left:8px;">(Expert-annotated ground truth)</span></div>
            </div>`;
            gtContainer.innerHTML = gtHTML;
            gtContainer.style.display = "block";
        } else {
            gtContainer.innerHTML = `<div class="ground-truth-box"><div class="gt-title">Ground Truth</div><div class="gt-row">Not available for this video (not in labelled dataset)</div></div>`;
            gtContainer.style.display = "block";
        }
    }

    // Binary result
    const isAbnormal = data.binary.is_abnormal;
    const binaryLabel = document.getElementById("binaryLabel");
    binaryLabel.textContent = data.binary.label;
    binaryLabel.className = "result-label " + (isAbnormal ? "abnormal" : "normal");

    const binaryBox = document.getElementById("binaryBox");
    binaryBox.style.borderColor = isAbnormal ? "#C62828" : "#2E7D32";

    const confFill = document.getElementById("binaryConfFill");
    confFill.style.width = (data.binary.confidence * 100) + "%";
    confFill.className = "confidence-fill " + (isAbnormal ? "abnormal" : "normal");

    document.getElementById("binaryConfText").textContent =
        `Confidence: ${(data.binary.confidence * 100).toFixed(1)}%`;

    // Show calibrated binary confidence
    const binaryCalText = document.getElementById("binaryCalText");
    if (data.is_calibrated && data.binary.calibrated_confidence !== undefined) {
        binaryCalText.innerHTML = `Calibrated: ${(data.binary.calibrated_confidence * 100).toFixed(1)}% \u2713 <span class="info-tooltip" title="Calibrated confidence adjusts the model's raw output using Temperature Scaling (deep learning) or Isotonic Regression (traditional ML) so that the percentage reflects the true likelihood of being correct. For example, 80% calibrated confidence means the model is correct ~80% of the time when it reports this confidence level.">&#9432;</span>`;
        binaryCalText.style.display = "block";
    } else {
        binaryCalText.style.display = "none";
    }

    // Severity result
    const sevLabel = document.getElementById("severityLabel");
    sevLabel.textContent = data.severity.label;
    sevLabel.className = "result-label severity-label severity-" + data.severity.class;

    document.getElementById("severityConfText").textContent =
        `Confidence: ${(data.severity.confidence * 100).toFixed(1)}%`;

    // Show calibrated severity confidence
    const severityCalText = document.getElementById("severityCalText");
    if (data.is_calibrated && data.severity.calibrated_confidence !== undefined) {
        severityCalText.innerHTML = `Calibrated: ${(data.severity.calibrated_confidence * 100).toFixed(1)}% \u2713 <span class="info-tooltip" title="Calibrated confidence adjusts the model's raw output so the percentage reflects the true likelihood of being correct.">&#9432;</span>`;
        severityCalText.style.display = "block";
    } else {
        severityCalText.style.display = "none";
    }

    // Severity bars
    const barsContainer = document.getElementById("severityBars");
    barsContainer.innerHTML = "";

    Object.entries(data.severity.probabilities).forEach(([label, prob], idx) => {
        const row = document.createElement("div");
        row.className = "sev-bar-row";
        row.innerHTML = `
            <span class="sev-bar-label">${label}</span>
            <div class="sev-bar-track">
                <div class="sev-bar-fill sev-fill-${idx}"
                     style="width: ${(prob * 100).toFixed(1)}%">
                    ${(prob * 100).toFixed(1)}%
                </div>
            </div>
        `;
        barsContainer.appendChild(row);
    });

    // Severity doughnut chart
    severityDoughnutChart = destroyChart(severityDoughnutChart);
    const calProbs = (data.is_calibrated && data.severity.calibrated_probabilities)
        ? data.severity.calibrated_probabilities : null;
    severityDoughnutChart = createSeverityDoughnut(
        'severityDoughnutChart', data.severity.probabilities, data.severity.label, calProbs
    );

    // Phase segmentation
    displayPhaseSegmentation(data);

    // Show annotated video section
    annotatedSection.style.display = "block";
    annotateBtn.disabled = false;
    annotateControls.style.display = "flex";
    annotateProgress.style.display = "none";
    videoPlayerContainer.style.display = "none";
    videoPhaseSection.style.display = "none";

    // Scroll to results
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ─── Display Phase Segmentation ──────────────────────────────────────────────
function displayPhaseSegmentation(data) {
    const phaseSection = document.getElementById("phaseSection");

    if (!data.phases || data.phases.length === 0) {
        phaseSection.style.display = "none";
        return;
    }

    phaseSection.style.display = "block";
    const timeline = document.getElementById("phaseTimeline");
    const details = document.getElementById("phaseDetails");
    timeline.innerHTML = "";
    details.innerHTML = "";

    const totalFrames = data.total_frames;
    const phaseColors = {
        "Sit-to-Stand": { bg: "phase-sit-to-stand", border: "#42A5F5" },
        "Walking Out": { bg: "phase-walking-out", border: "#66BB6A" },
        "Turning": { bg: "phase-turning", border: "#FFA726" },
        "Walking Back": { bg: "phase-walking-back", border: "#AB47BC" },
        "Turn-to-Sit": { bg: "phase-turn-to-sit", border: "#EF5350" },
    };

    // If ground truth phases are available, show GT vs SR comparison
    // Phase timeline bar
    const srBar = document.createElement("div");
    srBar.className = "phase-timeline-bar";
    data.phases.forEach(phase => {
        const duration = phase.end_frame - phase.start_frame;
        const widthPct = (duration / totalFrames * 100).toFixed(1);
        const colorInfo = phaseColors[phase.name] || { bg: "phase-sit-to-stand", border: "#42A5F5" };

        const seg = document.createElement("div");
        seg.className = `phase-segment ${colorInfo.bg}`;
        seg.style.width = widthPct + "%";
        seg.innerHTML = `<span class="phase-seg-label">${phase.name}</span><span class="phase-seg-frames">${duration}</span>`;
        seg.title = `${phase.name}: frames ${phase.start_frame}-${phase.end_frame} (${(phase.duration_sec).toFixed(1)}s)`;
        srBar.appendChild(seg);
    });
    timeline.appendChild(srBar);

    // Detail cards
    data.phases.forEach(phase => {
        const colorInfo = phaseColors[phase.name] || { bg: "phase-sit-to-stand", border: "#42A5F5" };
        const card = document.createElement("div");
        card.className = "phase-detail-card";
        card.style.borderLeftColor = colorInfo.border;
        card.innerHTML = `
            <div class="phase-detail-name">${phase.name}</div>
            <div class="phase-detail-info">
                Duration: ${phase.duration_sec.toFixed(2)}s<br>
                Frames: ${phase.start_frame} - ${phase.end_frame}
            </div>
        `;
        details.appendChild(card);
    });
}

// ─── Annotated Video Generation ──────────────────────────────────────────────
const annotatedSection = document.getElementById("annotatedSection");
const annotateBtn = document.getElementById("annotateBtn");
const annotateProgress = document.getElementById("annotateProgress");
const annotateStatus = document.getElementById("annotateStatus");
const annotateControls = document.getElementById("annotateControls");
const videoPlayerContainer = document.getElementById("videoPlayerContainer");
const annotatedVideo = document.getElementById("annotatedVideo");
const videoPhaseSection = document.getElementById("videoPhaseSection");

let lastPredictionData = null;

annotateBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    const model = document.querySelector('input[name="model"]:checked').value;

    // Show progress
    annotateControls.style.display = "none";
    annotateProgress.style.display = "flex";
    videoPlayerContainer.style.display = "none";
    videoPhaseSection.style.display = "none";
    annotateStatus.textContent = "Uploading video...";
    annotateBtn.disabled = true;

    const formData = new FormData();
    formData.append("video", selectedFile);
    formData.append("model", model);

    try {
        const resp = await fetch("/annotate", { method: "POST", body: formData });
        const data = await resp.json();

        if (data.error) {
            alert("Error: " + data.error);
            resetAnnotateUI();
            return;
        }

        // Poll for completion
        annotateStatus.textContent = "Processing video with MediaPipe...";
        pollAnnotationStatus(data.job_id);

    } catch (err) {
        alert("Request failed: " + err.message);
        resetAnnotateUI();
    }
});

async function pollAnnotationStatus(jobId) {
    const statusMessages = {
        "queued": "Waiting to start...",
        "processing": "Extracting keypoints with MediaPipe...",
        "segmenting": "Detecting gait phases...",
        "rendering": "Rendering annotated video frames...",
    };

    try {
        const resp = await fetch(`/annotate_status/${jobId}`);
        const data = await resp.json();

        if (data.status === "done") {
            // Video is ready!
            annotateProgress.style.display = "none";
            videoPlayerContainer.style.display = "block";

            annotatedVideo.src = data.video_url;
            annotatedVideo.load();

            // Show video info
            const info = document.getElementById("videoInfo");
            info.innerHTML = `
                <span>Prediction: <strong>${data.prediction.label}</strong> (${(data.prediction.confidence * 100).toFixed(1)}%)</span>
                <span>Severity: <strong>${data.prediction.severity}</strong></span>
                <span>Frames: ${data.total_frames}</span>
                <span>FPS: ${data.fps.toFixed(1)}</span>
            `;

            // Show phase timeline under video
            if (data.phases && data.phases.length > 0) {
                videoPhaseSection.style.display = "block";
                displayVideoPhases(data.phases, data.total_frames);
            }

            // Show controls again for re-generation
            annotateControls.style.display = "flex";
            annotateBtn.disabled = false;

            videoPlayerContainer.scrollIntoView({ behavior: "smooth", block: "center" });

        } else if (data.status === "error") {
            alert("Annotation failed: " + (data.error || "Unknown error"));
            resetAnnotateUI();

        } else {
            // Still processing
            annotateStatus.textContent = statusMessages[data.status] || "Processing...";
            setTimeout(() => pollAnnotationStatus(jobId), 2000);
        }
    } catch (err) {
        alert("Status check failed: " + err.message);
        resetAnnotateUI();
    }
}

function displayVideoPhases(phases, totalFrames) {
    const timeline = document.getElementById("videoPhaseTimeline");
    const details = document.getElementById("videoPhaseDetails");
    timeline.innerHTML = "";
    details.innerHTML = "";

    const phaseColors = {
        "Sit-to-Stand": { bg: "phase-sit-to-stand", border: "#42A5F5" },
        "Walking Out": { bg: "phase-walking-out", border: "#66BB6A" },
        "Turning": { bg: "phase-turning", border: "#FFA726" },
        "Walking Back": { bg: "phase-walking-back", border: "#AB47BC" },
        "Turn-to-Sit": { bg: "phase-turn-to-sit", border: "#EF5350" },
    };

    phases.forEach(phase => {
        const duration = phase.end_frame - phase.start_frame;
        const widthPct = (duration / totalFrames * 100).toFixed(1);
        const colorInfo = phaseColors[phase.name] || { bg: "phase-sit-to-stand", border: "#42A5F5" };

        const seg = document.createElement("div");
        seg.className = `phase-segment ${colorInfo.bg}`;
        seg.style.width = widthPct + "%";
        seg.textContent = phase.name;
        seg.title = `${phase.name}: frames ${phase.start_frame}-${phase.end_frame} (${phase.duration_sec.toFixed(1)}s)`;
        timeline.appendChild(seg);

        const card = document.createElement("div");
        card.className = "phase-detail-card";
        card.style.borderLeftColor = colorInfo.border;
        card.innerHTML = `
            <div class="phase-detail-name">${phase.name}</div>
            <div class="phase-detail-info">
                Duration: ${phase.duration_sec.toFixed(2)}s<br>
                Frames: ${phase.start_frame} - ${phase.end_frame}
            </div>
        `;
        details.appendChild(card);
    });
}

function resetAnnotateUI() {
    annotateProgress.style.display = "none";
    annotateControls.style.display = "flex";
    annotateBtn.disabled = false;
}

// ─── Display Comparison ──────────────────────────────────────────────────────
function displayComparison(data) {
    comparisonSection.style.display = "block";
    resultSection.style.display = "none";

    document.getElementById("compVideoName").textContent = `Video: ${data.video_name}`;

    // Ground truth banner for comparison view
    const compGtContainer = document.getElementById("compGroundTruth");
    if (compGtContainer) {
        if (data.ground_truth) {
            const gt = data.ground_truth;
            let gtHTML = `<div class="ground-truth-box comp-gt">
                <span class="gt-title">Ground Truth:</span>
                <span class="gt-chip ${gt.binary_label === 'Abnormal' ? 'abnormal' : 'normal'}">${gt.binary_label || 'N/A'}</span>
            </div>`;
            compGtContainer.innerHTML = gtHTML;
            compGtContainer.style.display = "block";
        } else {
            compGtContainer.innerHTML = `<div class="ground-truth-box comp-gt"><span class="gt-title">Ground Truth:</span> <span class="gt-chip">Not available for this video</span></div>`;
            compGtContainer.style.display = "block";
        }
    }

    const grid = document.getElementById("comparisonGrid");
    grid.innerHTML = "";

    // Create comparison charts
    compBinaryChart = destroyChart(compBinaryChart);
    compSeverityChart = destroyChart(compSeverityChart);
    compBinaryChart = createCompBinaryChart('compBinaryChart', data.results);
    compSeverityChart = createCompSeverityChart('compSeverityChart', data.results);

    const modelColors = {
        "BiLSTM": "#2196F3", "1D-CNN": "#FF5722", "MLP": "#4CAF50",
        "random_forest": "#FF9800", "xgboost": "#9C27B0", "svm": "#795548"
    };

    data.results.forEach(result => {
        if (result.error) return;

        const card = document.createElement("div");
        card.className = "comp-card";
        card.style.borderTopColor = modelColors[result.model] || "#999";
        card.style.borderTopWidth = "3px";

        const isAbnormal = result.binary.is_abnormal;
        const statusColor = isAbnormal ? "#C62828" : "#2E7D32";

        let sevBarsHTML = "";
        Object.entries(result.severity.probabilities).forEach(([label, prob], idx) => {
            sevBarsHTML += `
                <div class="comp-sev-row">
                    <span class="comp-sev-label">${label}</span>
                    <div class="comp-sev-track">
                        <div class="comp-sev-fill sev-fill-${idx}"
                             style="width:${(prob * 100).toFixed(1)}%"></div>
                    </div>
                    <span class="comp-sev-pct">${(prob * 100).toFixed(1)}%</span>
                </div>
            `;
        });

        card.innerHTML = `
            <div class="comp-header">
                <span class="comp-model-name">
                    <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${modelColors[result.model]}"></span>
                    ${result.model}
                </span>
                <span class="comp-time">${result.inference_time_ms}ms</span>
            </div>
            <div class="comp-result-row">
                <span class="comp-result-label">Gait Status</span>
                <span class="comp-result-value" style="color:${statusColor}">${result.binary.label}</span>
            </div>
            <div class="comp-result-row">
                <span class="comp-result-label">Confidence</span>
                <span class="comp-result-value">${(result.binary.confidence * 100).toFixed(1)}%</span>
            </div>
            ${result.is_calibrated ? `
            <div class="comp-result-row">
                <span class="comp-result-label">Calibrated</span>
                <span class="comp-result-value calibrated-badge">${(result.binary.calibrated_confidence * 100).toFixed(1)}% \u2713</span>
            </div>` : ''}
            <div class="comp-result-row">
                <span class="comp-result-label">Severity</span>
                <span class="comp-result-value">${result.severity.label}</span>
            </div>
            <div class="comp-sev-bars">${sevBarsHTML}</div>
        `;

        grid.appendChild(card);
    });

    comparisonSection.scrollIntoView({ behavior: "smooth", block: "start" });
}
