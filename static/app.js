/**
 * RadiologyAI — Frontend Application Logic
 * Handles file upload, API communication, and result rendering.
 */

// State
let selectedFile = null;

// DOM Elements
const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const previewImage = document.getElementById('previewImage');
const fileName = document.getElementById('fileName');
const analyzeBtn = document.getElementById('analyzeBtn');
const errorMessage = document.getElementById('errorMessage');
const loadingOverlay = document.getElementById('loadingOverlay');

// ============================
// File Upload Handling
// ============================

// Drag and drop
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

// Click to upload
uploadZone.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    // Validate file type
    const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/tiff', 'image/webp'];
    if (!allowedTypes.includes(file.type)) {
        showError('Unsupported file type. Please upload a PNG, JPEG, BMP, TIFF, or WebP image.');
        return;
    }

    // Validate file size (50MB)
    if (file.size > 50 * 1024 * 1024) {
        showError('File too large. Maximum file size is 50MB.');
        return;
    }

    selectedFile = file;
    hideError();

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        fileName.textContent = file.name;
        previewContainer.classList.add('visible');
        uploadZone.style.display = 'none';
    };
    reader.readAsDataURL(file);

    // Enable analyze button
    analyzeBtn.disabled = false;
}

function removeImage() {
    selectedFile = null;
    fileInput.value = '';
    previewContainer.classList.remove('visible');
    uploadZone.style.display = '';
    analyzeBtn.disabled = true;
    hideResults();
}

// ============================
// Analysis
// ============================

async function analyzeImage() {
    if (!selectedFile) return;

    // Show loading
    showLoading();
    analyzeBtn.disabled = true;
    analyzeBtn.classList.add('loading');

    try {
        // Simulate loading steps for UX
        simulateLoadingSteps();

        const formData = new FormData();
        formData.append('file', selectedFile);

        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.detail || `Server error (${response.status})`);
        }

        const data = await response.json();

        hideLoading();
        renderResults(data);

    } catch (error) {
        hideLoading();
        showError(error.message || 'Analysis failed. Please try again.');
        console.error('Analysis error:', error);
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.classList.remove('loading');
    }
}

// ============================
// Loading Animation
// ============================

function showLoading() {
    loadingOverlay.classList.add('visible');
    // Reset steps
    ['step1', 'step2', 'step3'].forEach(id => {
        const el = document.getElementById(id);
        el.className = 'loading-step';
        el.querySelector('.loading-step-icon').textContent = '⏳';
    });
    document.getElementById('step1').classList.add('active');
}

function hideLoading() {
    loadingOverlay.classList.remove('visible');
}

function simulateLoadingSteps() {
    setTimeout(() => {
        const step1 = document.getElementById('step1');
        step1.classList.remove('active');
        step1.classList.add('done');
        step1.querySelector('.loading-step-icon').textContent = '✅';

        const step2 = document.getElementById('step2');
        step2.classList.add('active');
    }, 2000);

    setTimeout(() => {
        const step2 = document.getElementById('step2');
        step2.classList.remove('active');
        step2.classList.add('done');
        step2.querySelector('.loading-step-icon').textContent = '✅';

        const step3 = document.getElementById('step3');
        step3.classList.add('active');
    }, 4000);
}

// ============================
// Render Results
// ============================

function renderResults(data) {
    renderClassification(data.classification);
    renderReport(data.report);
    renderContext(data.knowledge_context);
}

function renderClassification(classification) {
    const card = document.getElementById('classificationCard');
    const summarySection = document.getElementById('summarySection');
    const pathologyList = document.getElementById('pathologyList');

    // Summary badge
    const hasFindings = classification.has_findings;
    summarySection.innerHTML = `
        <div class="summary-badge ${hasFindings ? 'findings' : 'normal'}">
            ${hasFindings ? '⚡ Findings Detected' : '✅ No Significant Findings'}
        </div>
        <p class="summary-text">${classification.summary}</p>
    `;

    // Pathology bars
    pathologyList.innerHTML = '';
    const pathologies = classification.all_pathologies;
    const entries = Object.entries(pathologies).slice(0, 12); // Show top 12

    entries.forEach(([name, data], index) => {
        const cleanName = name.replace(/_/g, ' ');
        const item = document.createElement('div');
        item.className = 'pathology-item';
        item.style.animationDelay = `${index * 0.05}s`;

        item.innerHTML = `
            <div class="pathology-header">
                <span class="pathology-name">${cleanName}</span>
                <span>
                    <span class="pathology-confidence">${data.percentage}%</span>
                    <span class="severity-tag ${data.severity}">${data.severity}</span>
                </span>
            </div>
            <div class="pathology-bar-bg">
                <div class="pathology-bar ${data.severity}" id="bar-${index}"></div>
            </div>
        `;

        pathologyList.appendChild(item);

        // Animate bar width
        requestAnimationFrame(() => {
            setTimeout(() => {
                const bar = document.getElementById(`bar-${index}`);
                if (bar) bar.style.width = `${Math.max(data.percentage, 1)}%`;
            }, 100 + index * 80);
        });
    });

    card.classList.add('visible');
}

function renderReport(report) {
    const card = document.getElementById('reportCard');
    const content = document.getElementById('reportContent');
    const disclaimer = document.getElementById('reportDisclaimer');
    const meta = document.getElementById('reportMeta');

    // Format report text with bold section headers
    let formattedText = report.report_text
        .replace(/^(FINDINGS|CLINICAL SIGNIFICANCE|DIFFERENTIAL DIAGNOSIS|RECOMMENDATIONS|REFERENCE CONTEXT)/gm, '<strong>$1</strong>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    content.innerHTML = formattedText;
    disclaimer.textContent = report.disclaimer;

    // Meta info
    const date = new Date(report.generated_at);
    meta.innerHTML = `
        <div class="report-meta-item">
            <span>🤖</span>
            <span>Engine: ${report.model}</span>
        </div>
        <div class="report-meta-item">
            <span>🕐</span>
            <span>Generated: ${date.toLocaleString()}</span>
        </div>
        <div class="report-meta-item">
            <span>📄</span>
            <span>Type: ${report.report_type === 'ai_generated' ? 'AI-Generated' : 'Template-Based'}</span>
        </div>
    `;

    card.classList.add('visible');
}

function renderContext(context) {
    const card = document.getElementById('contextCard');
    const contextList = document.getElementById('contextList');

    if (!context || context.length === 0) {
        contextList.innerHTML = '<p class="summary-text">No additional medical context retrieved.</p>';
        card.classList.add('visible');
        return;
    }

    contextList.innerHTML = '';
    context.forEach((item, index) => {
        const div = document.createElement('div');
        div.className = 'context-item';
        div.style.animationDelay = `${index * 0.1}s`;

        // Truncate long content
        const truncated = item.content.length > 300
            ? item.content.substring(0, 300) + '...'
            : item.content;

        div.innerHTML = `
            <div class="context-item-header">
                <span class="context-source">📖 ${item.category.replace(/_/g, ' ')}</span>
                <span class="context-relevance">Relevance: ${(item.relevance_score * 100).toFixed(0)}%</span>
            </div>
            <div class="context-text">${truncated}</div>
        `;

        contextList.appendChild(div);
    });

    card.classList.add('visible');
}

// ============================
// Utilities
// ============================

function showError(message) {
    errorMessage.textContent = '❌ ' + message;
    errorMessage.classList.add('visible');
}

function hideError() {
    errorMessage.classList.remove('visible');
}

function hideResults() {
    ['classificationCard', 'reportCard', 'contextCard'].forEach(id => {
        document.getElementById(id).classList.remove('visible');
    });
}
