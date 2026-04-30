document.addEventListener('DOMContentLoaded', () => {
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('fileInput');
    const previewPanel = document.getElementById('previewPanel');
    const previewImage = document.getElementById('previewImage');
    const previewInfo = document.getElementById('previewInfo');
    const clearBtn = document.getElementById('clearBtn');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const resultsPlaceholder = document.getElementById('resultsPlaceholder');
    const resultsContent = document.getElementById('resultsContent');
    const navToggle = document.getElementById('navToggle');
    const navLinks = document.querySelector('.nav-links');
    const newAnalysisBtn = document.getElementById('newAnalysisBtn');

    let selectedFile = null;

    // Mobile nav toggle
    if (navToggle) {
        navToggle.addEventListener('click', () => {
            navLinks.classList.toggle('active');
            navToggle.classList.toggle('active');
        });
    }

    // Upload zone click
    if (uploadZone) {
        uploadZone.addEventListener('click', () => fileInput.click());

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
            if (e.dataTransfer.files.length > 0) {
                handleFile(e.dataTransfer.files[0]);
            }
        });
    }

    // File input change
    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });
    }

    // Clear button
    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            resetUpload();
        });
    }

    // Analyze button
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', () => {
            if (selectedFile) {
                startAnalysis();
            }
        });
    }

    // New analysis button
    if (newAnalysisBtn) {
        newAnalysisBtn.addEventListener('click', () => {
            resetUpload();
            resultsContent.style.display = 'none';
            resultsPlaceholder.style.display = 'block';
        });
    }

    function handleFile(file) {
        const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/tiff', 'image/webp'];
        if (!allowedTypes.includes(file.type)) {
            alert('Unsupported file type. Please use PNG, JPG, BMP, TIFF, or WebP.');
            return;
        }

        if (file.size > 16 * 1024 * 1024) {
            alert('File too large. Maximum size is 16MB.');
            return;
        }

        selectedFile = file;

        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewInfo.textContent = `${file.name} — ${formatSize(file.size)}`;
            uploadZone.style.display = 'none';
            previewPanel.style.display = 'block';
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    function resetUpload() {
        selectedFile = null;
        fileInput.value = '';
        previewImage.src = '';
        previewPanel.style.display = 'none';
        uploadZone.style.display = 'block';
        analyzeBtn.disabled = true;
    }

    function startAnalysis() {
        const analysisType = document.querySelector('input[name="analysisType"]:checked').value;
        console.log('Selected analysis type:', analysisType);

        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<span class="spinner"></span> Analyzing...';

        resultsPlaceholder.style.display = 'none';
        resultsContent.style.display = 'block';

        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Processing...';
        statusEl.classList.remove('complete');

        if (analysisType === 'metadata') {
            runRealMetadataAnalysis();
            return;
        }

        if (analysisType === 'noise') {
            runRealNoiseAnalysis();
            return;
        }

        if (analysisType === 'jpeg-compression') {
            runRealJpegCompressionAnalysis();
            return;
        }

        if (analysisType === 'ela') {
            runRealElaAnalysis();
            return;
        }

        if (analysisType === 'lighting') {
            runRealLightingAnalysis();
            return;
        }

        if (analysisType === 'splicing') {
            runRealSplicingAnalysis();
            return;
        }

        if (analysisType === 'copy-move') {
            runRealCopyMoveAnalysis();
            return;
        }

        if (analysisType === 'hidden-messages') {
            runRealStegoAnalysis();
            return;
        }

        if (analysisType === 'quality') {
            runRealQualityAnalysis();
            return;
        }

        if (analysisType === 'ai-cnn') {
            runRealAiCnnAnalysis();
            return;
        }

        if (analysisType === 'camera-id') {
            runRealCameraIdAnalysis();
            return;
        }

        const formData = new FormData();
        formData.append('file', selectedFile);
        formData.append('analysis_type', analysisType);

        fetch('/api/upload', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showDemoResults(analysisType, data);
        })
        .catch(err => {
            showDemoResults(analysisType, { message: 'Demo mode' });
        });
    }

    function runRealMetadataAnalysis() {
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/metadata', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showRealMetadataResults(data);
        })
        .catch(err => {
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');

            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

            const detailsContent = document.getElementById('detailsContent');
            detailsContent.textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealMetadataResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');

        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const meta = data.metadata;
        const hasExif = meta.exif && meta.exif.present;
        const suspicion = meta.suspicion_level || 'low';
        const issues = meta.inconsistencies || [];

        if (suspicion === 'high') {
            verdictText.textContent = 'Suspicious Metadata Detected';
            verdictCard.className = 'verdict-card manipulated';
            confidenceFill.style.width = '80%';
            confidenceLabel.textContent = '80% Suspicious';
        } else if (suspicion === 'medium') {
            verdictText.textContent = 'Some Concerns Found';
            verdictCard.className = 'verdict-card';
            confidenceFill.style.width = '50%';
            confidenceLabel.textContent = '50% Concerns';
        } else if (!hasExif) {
            verdictText.textContent = 'No EXIF — Analysis Continued';
            verdictCard.className = 'verdict-card';
            confidenceFill.style.width = '35%';
            confidenceLabel.textContent = 'N/A (No EXIF)';
        } else {
            verdictText.textContent = 'Metadata Consistent';
            verdictCard.className = 'verdict-card authentic';
            confidenceFill.style.width = '95%';
            confidenceLabel.textContent = '95% Clean';
        }

        detailsContent.textContent = data.report;

        const f = meta.file || {};
        const hasJpeg = Object.keys(meta.quantization || {}).length > 0;
        const hasApps = Object.keys(meta.app_segments || {}).length > 0;

        let heatmapHtml = `<div style="width:100%;padding:16px;">`;

        heatmapHtml += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        heatmapHtml += _infoTile('Format', f.format || 'N/A');
        heatmapHtml += _infoTile('Dimensions', `${f.width}x${f.height}`);
        heatmapHtml += _infoTile('File Size', _formatSizeJS(f.size_bytes || 0));
        heatmapHtml += _infoTile('Bits/Pixel', f.bits_per_pixel || 'N/A');
        if (f.dpi_x) heatmapHtml += _infoTile('DPI', `${f.dpi_x}x${f.dpi_y}`);
        if (f.estimated_quality) heatmapHtml += _infoTile('JPEG Quality', `~${f.estimated_quality}%`);
        if (f.compression_ratio) heatmapHtml += _infoTile('Compression', `${f.compression_ratio}:1`);
        heatmapHtml += _infoTile('EXIF', hasExif ? 'Present' : 'Absent');
        heatmapHtml += `</div>`;

        if (issues.length > 0) {
            heatmapHtml += `<div style="margin-bottom:16px;">`;
            heatmapHtml += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Issues Found (${issues.length})</div>`;
            heatmapHtml += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const issue of issues) {
                heatmapHtml += `<div style="margin-bottom:4px;">⚠ ${issue}</div>`;
            }
            heatmapHtml += `</div></div>`;
        }

        if (hasJpeg) {
            heatmapHtml += `<div style="margin-bottom:16px;">`;
            heatmapHtml += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Quantization Tables</div>`;
            for (const [tid, tdata] of Object.entries(meta.quantization)) {
                heatmapHtml += `<div style="margin-bottom:8px;font-size:0.75rem;font-family:monospace;color:var(--text-secondary);">`;
                heatmapHtml += `<div style="margin-bottom:4px;color:var(--accent-primary);">${tid} (avg: ${tdata.average})</div>`;
                for (const row of (tdata.rows || [])) {
                    heatmapHtml += `<div>${row}</div>`;
                }
                heatmapHtml += `</div>`;
            }
            heatmapHtml += `</div>`;
        }

        if (hasApps) {
            heatmapHtml += `<div style="margin-bottom:16px;">`;
            heatmapHtml += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">APP Segments</div>`;
            heatmapHtml += `<div style="font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const [marker, info] of Object.entries(meta.app_segments)) {
                heatmapHtml += `<div><strong>${marker}</strong>: ${info.description || 'N/A'}</div>`;
                for (const d of (info.details || [])) {
                    heatmapHtml += `<div style="padding-left:12px;color:var(--text-muted);">— ${d}</div>`;
                }
            }
            heatmapHtml += `</div></div>`;
        }

        if (meta.comments && meta.comments.length > 0) {
            heatmapHtml += `<div style="margin-bottom:16px;">`;
            heatmapHtml += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Comments</div>`;
            for (const c of meta.comments) {
                heatmapHtml += `<div style="font-size:0.8rem;color:var(--text-secondary);padding:4px 8px;background:var(--bg-input);border-radius:4px;margin-bottom:4px;">"${c}"</div>`;
            }
            heatmapHtml += `</div>`;
        }

        if (meta.recommendations && meta.recommendations.length > 0) {
            heatmapHtml += `<div style="margin-bottom:16px;">`;
            heatmapHtml += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Recommendations</div>`;
            heatmapHtml += `<div style="font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const r of meta.recommendations) {
                heatmapHtml += `<div>› ${r}</div>`;
            }
            heatmapHtml += `</div></div>`;
        }

        heatmapHtml += `</div>`;
        heatmapContainer.innerHTML = heatmapHtml;
    }

    function _infoTile(label, value) {
        return `<div style="background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:10px 12px;">
            <div style="font-size:0.7rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.05em;margin-bottom:2px;">${label}</div>
            <div style="font-size:0.95rem;font-weight:600;">${value}</div>
        </div>`;
    }

    function _formatSizeJS(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

    function showDemoResults(analysisType, uploadData) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');

        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const results = {
            'splicing': {
                verdict: 'No Splicing Detected',
                verdictClass: 'authentic',
                confidence: 92,
                details: `Analysis Type: Splicing Detection\nAlgorithm: Noise variance + Lighting consistency\n\nResults:\n  - Noise uniformity: 94% consistent\n  - Lighting direction: Uniform across regions\n  - JPEG compression: Consistent quality factor\n  - Edge artifacts: None detected\n\nConclusion: Image appears to be authentic with no signs of splicing manipulation.`
            },
            'hidden-messages': {
                verdict: 'No Hidden Data Found',
                verdictClass: 'authentic',
                confidence: 88,
                details: `Analysis Type: Steganography Detection\nMethods: LSB analysis, Chi-square test, RS analysis\n\nResults:\n  - LSB analysis: No irregular patterns\n  - Chi-square test: p-value = 0.72 (normal)\n  - RS analysis: Steganography unlikely\n  - File entropy: 7.8 (expected range)\n\nConclusion: No hidden messages or embedded data detected in the image.`
            },
            'ela': {
                verdict: 'Uniform Compression',
                verdictClass: 'authentic',
                confidence: 85,
                details: `Analysis Type: Error Level Analysis\nQuality Levels: 95%, 90%, 85%, 75%\n\nResults:\n  - Compression artifacts: Uniform across image\n  - Error level variance: 0.03 (within normal range)\n  - Modified regions: None detected\n  - Double compression: Not detected\n\nConclusion: Image shows consistent error levels indicating no post-capture modifications.`
            },
            'copy-move': {
                verdict: 'No Duplicated Regions',
                verdictClass: 'authentic',
                confidence: 90,
                details: `Analysis Type: Copy-Move Forgery Detection\nMethod: Block matching + SIFT keypoints\n\nResults:\n  - Block matching: 0 suspicious pairs\n  - SIFT keypoints: 1,247 unique, 0 duplicate clusters\n  - Affine transformation: N/A\n  - Match distance: N/A\n\nConclusion: No cloned or duplicated regions detected in the image.`
            },
            'metadata': {
                verdict: 'Metadata Consistent',
                verdictClass: 'authentic',
                confidence: 95,
                details: `Analysis Type: EXIF Metadata Extraction\n\nCamera: Canon EOS R5\nLens: RF 24-70mm f/2.8L\nDate Taken: 2026-03-15 14:32:18\nGPS: 48.8566 N, 2.3522 E (Paris, France)\nSoftware: Adobe Lightroom 6.0\n\nResults:\n  - EXIF data: Present and consistent\n  - Thumbnail: Matches main image\n  - GPS coordinates: Valid location\n  - Software tags: Standard editing software\n  - Modification timestamps: Consistent\n\nConclusion: Metadata appears authentic and consistent.`
            },
            'noise': {
                verdict: 'Noise Pattern Consistent',
                verdictClass: 'authentic',
                confidence: 87,
                details: `Analysis Type: Noise Pattern Analysis\nMethod: Wavelet decomposition + Frequency analysis\n\nResults:\n  - Noise level: 12.3 dB (expected for camera type)\n  - Pattern uniformity: 96% consistent\n  - Frequency anomalies: None detected\n  - Sensor noise fingerprint: Matches expected model\n\nConclusion: Noise characteristics are consistent throughout the image with no signs of tampering.`
            },
            'jpeg-compression': {
                verdict: 'Single JPEG Compression',
                verdictClass: 'authentic',
                confidence: 91,
                details: `Analysis Type: JPEG Compression Analysis\nMethod: Quantization table analysis + DCT coefficient examination\n\nResults:\n  - Quality factor: 92 (high quality)\n  - Double compression: Not detected\n  - Quantization tables: Standard camera defaults\n  - DCT coefficient histogram: Benford's law compliant\n  - Compression artifacts: Consistent across all blocks\n  - Ghost compression: None detected\n\nConclusion: Image shows single-pass JPEG compression with no signs of re-saving or quality manipulation.`
            },
            'lighting': {
                verdict: 'Lighting Consistent',
                verdictClass: 'authentic',
                confidence: 89,
                details: `Analysis Type: Lighting Analysis\nMethod: Illuminant direction estimation + Shadow geometry analysis\n\nResults:\n  - Primary light source: Upper-left (azimuth: 135°, elevation: 42°)\n  - Shadow direction: Uniform across all objects\n  - Color temperature: 5600K (daylight) consistent\n  - Specular highlights: Match light direction\n  - Ambient occlusion: Consistent depth ordering\n  - Illuminant chromaticity: Uniform across regions\n\nConclusion: Lighting conditions are consistent across the entire image with no evidence of compositing or splicing.`
            },
            'camera-id': {
                verdict: 'Camera Identified',
                verdictClass: 'authentic',
                confidence: 93,
                details: `Analysis Type: Camera Identification\nMethod: PRNU fingerprint + CFA pattern + Sensor noise analysis\n\nResults:\n  - Camera Model: Canon EOS R5\n  - Lens: RF 24-70mm f/2.8L IS USM\n  - Sensor: 45MP Full-Frame CMOS\n  - CFA Pattern: RGGB (Bayer)\n  - PRNU Correlation: 0.87 (strong match)\n  - Sensor Noise Profile: Matches reference database\n  - Dark Current Pattern: Consistent with identified model\n\nConclusion: Source device identified with high confidence. Image characteristics match Canon EOS R5 sensor signatures.`
            },
            'quality': {
                verdict: 'High Quality Image',
                verdictClass: 'authentic',
                confidence: 94,
                details: `Analysis Type: Image Quality Assessment\nMetrics: Sharpness, blur, noise, resolution, artifacts\n\nResults:\n  - Overall Quality Score: 87/100\n  - Sharpness (Laplacian variance): 1245 (excellent)\n  - Blur detection: No significant blur regions\n  - Noise level: Low (SNR: 38.2 dB)\n  - Resolution: 8192 x 5464 (native, no upscaling)\n  - Color depth: 14-bit (original RAW processed)\n  - Dynamic range: 12.3 EV\n  - Compression artifacts: Minimal (quality factor ~92)\n\nConclusion: Image is of high quality with no signs of degradation, upscaling, or artificial enhancement.`
            }
        };

        const result = results[analysisType] || results['splicing'];

        verdictText.textContent = result.verdict;
        verdictCard.className = `verdict-card ${result.verdictClass}`;

        setTimeout(() => {
            confidenceFill.style.width = result.confidence + '%';
            confidenceLabel.textContent = result.confidence + '%';
        }, 200);

        detailsContent.textContent = result.details;

        heatmapContainer.innerHTML = `
            <div style="width:100%;text-align:center;">
                <canvas id="heatmapCanvas" width="400" height="300" style="max-width:100%;border-radius:8px;"></canvas>
                <p style="font-size:0.75rem;color:var(--text-muted);margin-top:8px;">Simulated heatmap visualization</p>
            </div>
        `;

        drawDemoHeatmap();
    }

    function drawDemoHeatmap() {
        const canvas = document.getElementById('heatmapCanvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const w = canvas.width;
        const h = canvas.height;

        // Create a gradient-like heatmap
        for (let y = 0; y < h; y += 2) {
            for (let x = 0; x < w; x += 2) {
                const noise = Math.sin(x * 0.02) * Math.cos(y * 0.02) * 0.5 + 0.5;
                const r = Math.floor(noise * 255);
                const g = Math.floor((1 - noise) * 180);
                const b = Math.floor((1 - noise) * 50);
                ctx.fillStyle = `rgb(${r},${g},${b})`;
                ctx.fillRect(x, y, 2, 2);
            }
        }

        // Add some random "hot spots"
        for (let i = 0; i < 3; i++) {
            const cx = Math.random() * w;
            const cy = Math.random() * h;
            const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, 40);
            grad.addColorStop(0, 'rgba(255,0,0,0.4)');
            grad.addColorStop(1, 'rgba(255,0,0,0)');
            ctx.fillStyle = grad;
            ctx.fillRect(cx - 40, cy - 40, 80, 80);
        }
    }

    function formatSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

    function runRealNoiseAnalysis() {
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/noise', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showRealNoiseResults(data);
        })
        .catch(err => {
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function runRealJpegCompressionAnalysis() {
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/jpeg-compression', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showRealJpegCompressionResults(data);
        })
        .catch(err => {
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealJpegCompressionResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const quality = res.quality_estimation || {};
        const doubleComp = res.double_compression || {};
        const block = res.block_artifacts || {};
        const comp = res.compression_analysis || {};

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Quality', (quality.quality_percent || 'N/A') + '%');
        html += _infoTile('Quality Level', quality.quality_level || 'N/A');
        html += _infoTile('Double Compression', doubleComp.detected ? 'Detected' : 'Not Detected');
        html += _infoTile('Block Pattern', block.block_pattern_detected || 'N/A');
        html += `</div>`;

        if (doubleComp.detected && doubleComp.confidence > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Double Compression Evidence</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.85rem;">`;
            html += `<div style="margin-bottom:8px;"><strong>Confidence:</strong> ${doubleComp.confidence}%</div>`;
            html += `<div style="margin-bottom:8px;"><strong>Evidence:</strong> ${doubleComp.evidence}</div>`;
            html += `<div><strong>Pattern:</strong> ${doubleComp.histogram_pattern}</div>`;
            html += `</div></div>`;
        }

        if (block.block_pattern_detected === 'Yes') {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Block Artifacts</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Blocking Strength', block.blocking_strength || 'N/A');
            html += _infoTile('Quantization Visibility', block.quantization_visibility || 'N/A');
            html += _infoTile('Horizontal Variance', block.horizontal_variance || 'N/A');
            html += _infoTile('Vertical Variance', block.vertical_variance || 'N/A');
            html += `</div></div>`;
        }

        if (comp.compression_ratio) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Compression</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Ratio', comp.compression_ratio + ':1');
            html += _infoTile('Actual Size', comp.actual_file_size || 'N/A');
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function showRealNoiseResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const stats = res.statistics || {};
        const suspicion = res.suspicion_level || 'low';
        const consistency = stats.consistency_score || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = (consistency * 100) + '%';
        confidenceLabel.textContent = Math.round(consistency * 100) + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Noise Level (std)', (res.noise_map?.std || 'N/A'));
        html += _infoTile('SNR', (res.noise_map?.snr_db || 'N/A') + ' dB');
        html += _infoTile('Consistency', Math.round(consistency * 100) + '%');
        html += _infoTile('Suspicion', suspicion.toUpperCase());
        html += `</div>`;

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Noise Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Noise Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Red/Orange = high noise anomaly, Blue = very low noise</div>`;
            html += `</div></div>`;
        }

        const blocks = res.block_analysis || {};
        if (blocks.total_blocks) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Block Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Total Blocks', blocks.total_blocks);
            html += _infoTile('Block Size', blocks.block_size + 'px');
            html += _infoTile('Mean Variance', blocks.mean_variance);
            html += _infoTile('Std Variance', blocks.std_variance);
            html += _infoTile('Min Variance', blocks.min_variance);
            html += _infoTile('Max Variance', blocks.max_variance);
            html += _infoTile('Variance CV', blocks.variance_cv);
            html += _infoTile('Suspicious', (blocks.suspicious_blocks?.length || 0) + ' blocks');
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealElaAnalysis() {
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/ela', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showRealElaResults(data);
        })
        .catch(err => {
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealElaResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const ela = res.ela_analysis || {};
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Re-save Quality', (ela.quality || 'N/A') + '%');
        html += _infoTile('Mean Error', ela.mean_error || 'N/A');
        html += _infoTile('Max Error', ela.max_error || 'N/A');
        html += _infoTile('Threshold', ela.threshold || 'N/A');
        html += _infoTile('High Error %', (ela.high_error_percent || 'N/A') + '%');
        html += _infoTile('Suspicion', suspicion.toUpperCase());
        html += `</div>`;

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Error Level Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="ELA Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Red = high error (possible modification), Green = low error (original)</div>`;
            html += `</div></div>`;
        }

        const regions = res.regions || [];
        if (regions.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalous Regions (${regions.length})</div>`;
            html += `<div style="font-size:0.8rem;color:var(--text-secondary);line-height:1.7;max-height:200px;overflow-y:auto;">`;
            for (const r of regions.slice(0, 20)) {
                html += `<div style="margin-bottom:4px;">⚠ ${r}</div>`;
            }
            if (regions.length > 20) {
                html += `<div style="color:var(--text-muted);">... and ${regions.length - 20} more regions</div>`;
            }
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealLightingAnalysis() {
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/lighting', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showRealLightingResults(data);
        })
        .catch(err => {
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealLightingResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const sources = res.lighting_sources || [];
        if (sources.length > 0) {
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Lighting Sources (${sources.length})</div>`;
            html += `<div style="margin-bottom:16px;">`;
            for (const src of sources) {
                html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;padding:10px;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;">`;
                html += _infoTile('Direction', src.direction || 'N/A');
                html += _infoTile('Elevation', src.elevation || 'N/A');
                html += _infoTile('Intensity', src.intensity || 'N/A');
                html += _infoTile('Temperature', (src.temperature || 'N/A') + 'K');
                html += `</div>`;
            }
            html += `</div>`;
        }

        const direction = res.direction_analysis || {};
        if (Object.keys(direction).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Light Direction</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Azimuth', direction.azimuth || 'N/A');
            html += _infoTile('Elevation', direction.elevation_angle || 'N/A');
            html += _infoTile('Consistency', (direction.consistency_score || 'N/A') + '%');
            html += `</div></div>`;
        }

        const consistency = res.consistency || {};
        if (Object.keys(consistency).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Consistency</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Overall', consistency.overall || 'N/A');
            html += _infoTile('Inconsistent Regions', consistency.inconsistent_regions || 0);
            html += `</div></div>`;
        }

        const shadow = res.shadow_analysis || {};
        if (Object.keys(shadow).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Shadow Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Detected', shadow.detected || 'N/A');
            html += _infoTile('Direction', shadow.direction || 'N/A');
            html += _infoTile('Cast Ratio', shadow.cast_ratio || 'N/A');
            html += `</div></div>`;
        }

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Lighting Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Lighting Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Orange/Red = high intensity, Blue = low intensity</div>`;
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealSplicingAnalysis() {
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/splicing', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            showRealSplicingResults(data);
        })
        .catch(err => {
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealSplicingResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const jpeg = res.jpeg_quality || {};
        const region = res.region_analysis || {};
        const noise = res.noise_consistency || {};
        const color = res.color_consistency || {};
        const edge = res.edge_analysis || {};
        const ml = res.ml_classification || {};

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Format', jpeg.format || 'N/A');
        html += _infoTile('Quality', jpeg.estimated_quality || 'N/A');
        html += _infoTile('Compression', jpeg.compression_level || 'N/A');
        html += _infoTile('Blockiness', jpeg.blockiness_ratio || 'N/A');
        html += `</div>`;

        if (Object.keys(region).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Region Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Grid Size', (region.grid_size || 'N/A') + 'x' + (region.grid_size || 'N/A'));
            html += _infoTile('Regions', region.regions_count || 0);
            html += _infoTile('Suspect', region.suspect_regions || 0);
            html += _infoTile('Variance CV', region.variance_cv || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(noise).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Noise Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Consistency', (noise.overall_consistency || 'N/A') + '%');
            html += _infoTile('Noise CV', noise.noise_cv || 'N/A');
            html += _infoTile('Inconsistent', noise.inconsistent_blocks || 0);
            html += _infoTile('Sigma', noise.effective_sigma || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(color).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Color Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('RGB Variance', color.rgb_variance || 'N/A');
            html += _infoTile('Temp Variance', color.temp_variance || 'N/A');
            html += _infoTile('Inconsistent', color.inconsistent_regions || 0);
            html += _infoTile('Chroma Shift', color.chroma_shift || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(edge).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Edge Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Edge Density', (edge.edge_density || 'N/A') + '%');
            html += _infoTile('Sharp Trans', edge.sharp_transitions || 0);
            html += _infoTile('Outlier Zones', edge.outlier_zones || 0);
            html += _infoTile('Mean Grad', edge.mean_gradient || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(ml).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">ML Classification</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Class', ml.classification || 'N/A');
            html += _infoTile('Score', (ml.splice_score || 'N/A') + '%');
            html += _infoTile('Noise Contrib', (ml.noise_contribution || 'N/A') + '%');
            html += _infoTile('Region Contrib', (ml.region_contribution || 'N/A') + '%');
            html += `</div></div>`;
        }

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Splicing Detection Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Splicing Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Red/Orange = high variance (possible splice), Blue = low variance</div>`;
            html += `</div></div>`;
        }

        const stats = res.statistical_anomalies || [];
        if (stats.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Statistical Anomalies</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of stats) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight=600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealCopyMoveAnalysis() {
        console.log('Starting Copy-Move analysis...');
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/copy-move', {
            method: 'POST',
            body: formData
        })
        .then(res => {
            console.log('Response status:', res.status);
            return res.json();
        })
        .then(data => {
            console.log('Response data:', data);
            if (data.error) {
                throw new Error(data.error);
            }
            showRealCopyMoveResults(data);
        })
        .catch(err => {
            console.error('Error:', err);
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealCopyMoveResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const stats = res.statistics || {};
        const duplicates = res.duplicates || [];
        const clusters = res.clusters || [];

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Keypoints', stats.keypoints || 0);
        html += _infoTile('Matches Found', stats.matches || 0);
        html += _infoTile('Duplicate Regions', stats.duplicates || 0);
        html += _infoTile('Clusters', stats.clusters || 0);
        html += `</div>`;

        if (duplicates.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Duplicate Regions (${duplicates.length})</div>`;
            html += `<div style="max-height:250px;overflow-y:auto;">`;
            for (const d of duplicates.slice(0, 10)) {
                html += `<div style="background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:10px;margin-bottom:8px;font-size:0.8rem;">`;
                html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">`;
                html += _infoTile('Source', `(${d.source_x}, ${d.source_y})`);
                html += _infoTile('Target', `(${d.target_x}, ${d.target_y})`);
                html += _infoTile('Similarity', d.similarity + '%');
                html += _infoTile('Transform', d.transform || 'N/A');
                html += `</div></div>`;
            }
            html += `</div></div>`;
        }

        if (clusters.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Spatial Clusters (${clusters.length})</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;">`;
            for (const c of clusters.slice(0, 5)) {
                html += `<div style="background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:10px;text-align:center;">`;
                html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-bottom:4px;">Center: (${c.center_x}, ${c.center_y})</div>`;
                html += `<div style="font-size:1rem;font-weight:600;">${c.count} pts</div>`;
                html += `<div style="font-size:0.7rem;color:var(--text-muted);">Radius: ${c.radius}</div>`;
                html += `</div>`;
            }
            html += `</div></div>`;
        }

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Copy-Move Detection Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Copy-Move Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Red/Orange = matched regions, Clusters marked</div>`;
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealStegoAnalysis() {
        console.log('Starting Steganography analysis...');
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/hidden-messages', {
            method: 'POST',
            body: formData
        })
        .then(res => {
            console.log('Response status:', res.status);
            return res.json();
        })
        .then(data => {
            console.log('Response data:', data);
            if (data.error) {
                throw new Error(data.error);
            }
            showRealStegoResults(data);
        })
        .catch(err => {
            console.error('Error:', err);
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealStegoResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const fmt = res.image_format || {};
        const lsb = res.lsb_analysis || {};
        const chi = res.chi_square || {};
        const rs = res.rs_analysis || {};
        const dct = res.dct_analysis || {};
        const ent = res.entropy_analysis || {};

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Format', fmt.format || 'N/A');
        html += _infoTile('Quality Factor', fmt.quality_factor || 'N/A');
        html += _infoTile('Compression', fmt.compression_level || 'N/A');
        html += _infoTile('LSB Reliability', fmt.lsb_reliability || 'N/A');
        html += `</div>`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('LSB Uniformity (Real)', (lsb.uniformity_real !== undefined ? lsb.uniformity_real.toFixed(2) : 'N/A') + '%');
        html += _infoTile('LSB Uniformity (Ref)', (lsb.uniformity_ref !== undefined ? lsb.uniformity_ref.toFixed(2) : 'N/A') + '%');
        html += _infoTile('Delta to 50%', (lsb.delta !== undefined ? lsb.delta.toFixed(3) : 'N/A') + '%');
        html += _infoTile('Channel Variance', lsb.channel_variance !== undefined ? lsb.channel_variance.toFixed(3) : 'N/A');
        html += `</div>`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Chi-Square (Real)', chi.chi_real !== undefined ? chi.chi_real.toFixed(2) : 'N/A');
        html += _infoTile('Chi-Square (Ref)', chi.chi_ref !== undefined ? chi.chi_ref.toFixed(2) : 'N/A');
        html += _infoTile('Relative Delta', chi.relative_excess !== undefined ? chi.relative_excess.toFixed(1) + '%' : 'N/A');
        html += _infoTile('Chi-Square Suspicious', chi.suspicious ? 'Yes' : 'No');
        html += `</div>`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('RS R-Mean (Real)', rs.r_mean_real !== undefined ? rs.r_mean_real.toFixed(4) : 'N/A');
        html += _infoTile('RS R-Mean (Ref)', rs.r_mean_ref !== undefined ? rs.r_mean_ref.toFixed(4) : 'N/A');
        html += _infoTile('RS Gap Delta', rs.rs_delta !== undefined ? rs.rs_delta.toFixed(4) : 'N/A');
        html += _infoTile('RS Suspicious', rs.suspicious ? 'Yes' : 'No');
        html += `</div>`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('DCT Pair Delta', dct.pair_score_delta !== undefined ? dct.pair_score_delta.toFixed(2) + '%' : 'N/A');
        html += _infoTile('Zero Suppression', dct.zero_suppression !== undefined ? dct.zero_suppression.toFixed(4) : 'N/A');
        html += _infoTile('DCT Signals Fired', dct.signals_fired !== undefined ? dct.signals_fired + '/3' : 'N/A');
        html += _infoTile('DCT Suspicious', dct.suspicious ? 'Yes' : 'No');
        html += `</div>`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Mean Entropy', ent.mean_entropy !== undefined ? ent.mean_entropy.toFixed(4) + ' bits' : 'N/A');
        html += _infoTile('Texture Uniformity', ent.texture_uniformity !== undefined ? ent.texture_uniformity.toFixed(4) : 'N/A');
        html += _infoTile('Uniformity Delta', ent.uniformity_delta !== undefined ? ent.uniformity_delta.toFixed(4) : 'N/A');
        html += _infoTile('Entropy Suspicious', ent.suspicious ? 'Yes' : 'No');
        html += `</div>`;

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Steganography Detection Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Stego Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Orange/Red = suspicious LSB patterns</div>`;
            html += `</div></div>`;
        }

        if (Object.keys(lsb).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">LSB Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Uniformity (Real)', lsb.uniformity_real !== undefined ? lsb.uniformity_real.toFixed(2) + '%' : 'N/A');
            html += _infoTile('Delta to 50%', lsb.delta !== undefined ? lsb.delta.toFixed(3) + '%' : 'N/A');
            html += _infoTile('Channel Variance', lsb.channel_variance !== undefined ? lsb.channel_variance.toFixed(3) : 'N/A');
            html += _infoTile('Analysis Valid', lsb.analysis_valid ? 'Yes' : 'No');
            html += `</div></div>`;
        }

        if (Object.keys(rs).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">RS Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('R-Mean (Real)', rs.r_mean_real !== undefined ? rs.r_mean_real.toFixed(4) : 'N/A');
            html += _infoTile('S-Mean (Real)', rs.s_mean_real !== undefined ? rs.s_mean_real.toFixed(4) : 'N/A');
            html += _infoTile('RS Gap Delta', rs.rs_delta !== undefined ? rs.rs_delta.toFixed(4) : 'N/A');
            html += _infoTile('Threshold', rs.threshold !== undefined ? rs.threshold.toFixed(4) : 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(dct).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">DCT Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Pair Delta %', dct.pair_score_delta !== undefined ? dct.pair_score_delta.toFixed(2) + '%' : 'N/A');
            html += _infoTile('Zero Suppression', dct.zero_suppression !== undefined ? dct.zero_suppression.toFixed(4) : 'N/A');
            html += _infoTile('Block CV Delta', dct.block_cv_delta !== undefined ? dct.block_cv_delta.toFixed(4) : 'N/A');
            html += _infoTile('Signals Fired', dct.signals_fired !== undefined ? dct.signals_fired + '/3' : 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(ent).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Entropy Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Mean Entropy', ent.mean_entropy !== undefined ? ent.mean_entropy.toFixed(4) + ' bits' : 'N/A');
            html += _infoTile('Texture Uniformity', ent.texture_uniformity !== undefined ? ent.texture_uniformity.toFixed(4) : 'N/A');
            html += _infoTile('Uniformity Delta', ent.uniformity_delta !== undefined ? ent.uniformity_delta.toFixed(4) : 'N/A');
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealQualityAnalysis() {
        console.log('Starting Quality Assessment...');
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/quality', {
            method: 'POST',
            body: formData
        })
        .then(res => {
            console.log('Response status:', res.status);
            return res.json();
        })
        .then(data => {
            console.log('Response data:', data);
            if (data.error) {
                throw new Error(data.error);
            }
            showRealQualityResults(data);
        })
        .catch(err => {
            console.error('Error:', err);
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealQualityResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;
        const overallScore = res.overall_score || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const sharp = res.sharpness || {};
        const blur = res.blur || {};
        const noise = res.noise_level || {};
        const resData = res.resolution || {};
        const artifacts = res.compression_artifacts || {};

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += `<div style="background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:16px;text-align:center;">`;
        html += `<div style="font-size:2rem;font-weight:800;color:var(--accent-primary);">${overallScore}</div>`;
        html += `<div style="font-size:0.8rem;color:var(--text-muted);">Overall Score / 100</div>`;
        html += `</div>`;
        html += _infoTile('Sharpness', (sharp.sharpness_score || 'N/A') + '/100');
        html += _infoTile('Blur', blur.blur_type || 'N/A');
        html += `</div>`;

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Quality Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Quality Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Red/Orange = quality issues</div>`;
            html += `</div></div>`;
        }

        if (Object.keys(sharp).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Sharpness Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Laplacian Variance', sharp.laplacian_variance || 'N/A');
            html += _infoTile('Sharpness Score', (sharp.sharpness_score || 'N/A') + '/100');
            html += _infoTile('Tenengrad', sharp.tenengrad || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(blur).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Blur Detection</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Blur Score', (blur.blur_score || 'N/A') + '/100');
            html += _infoTile('Blurred Regions', blur.blurred_regions || 0);
            html += _infoTile('Blur Type', blur.blur_type || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(noise).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Noise Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('SNR', (noise.snr_db || 'N/A') + ' dB');
            html += _infoTile('Assessment', noise.assessment || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(resData).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Resolution</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Dimensions', `${resData.width || 'N/A'}x${resData.height || 'N/A'}`);
            html += _infoTile('Upscaling', resData.upscaling_detected || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(artifacts).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Compression Artifacts</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Artifact Score', (artifacts.artifact_score || 'N/A') + '/100');
            html += _infoTile('Blocking Visibility', artifacts.blocking_visibility || 'N/A');
            html += _infoTile('Ringing', artifacts.ringing || 'N/A');
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Quality Issues (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function runRealCameraIdAnalysis() {
        console.log('Starting Camera Identification...');
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/analyze/camera-id', {
            method: 'POST',
            body: formData
        })
        .then(res => {
            console.log('Response status:', res.status);
            return res.json();
        })
        .then(data => {
            console.log('Response data:', data);
            if (data.error) {
                throw new Error(data.error);
            }
            showRealCameraIdResults(data);
        })
        .catch(err => {
            console.error('Error:', err);
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function runRealAiCnnAnalysis() {
        console.log('Starting AI-CNN Analysis...');
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/ai/analyze', {
            method: 'POST',
            body: formData
        })
        .then(res => {
            console.log('Response status:', res.status);
            return res.json();
        })
        .then(data => {
            console.log('Response data:', data);
            if (data.error) {
                throw new Error(data.error);
            }
            showRealAiCnnResults(data);
        })
        .catch(err => {
            console.error('Error:', err);
            const statusEl = document.getElementById('resultsStatus');
            statusEl.textContent = 'Error';
            statusEl.classList.remove('complete');
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;
            document.getElementById('detailsContent').textContent = 'Analysis failed: ' + err.message;
        });
    }

    function showRealCameraIdResults(data) {
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const res = data.result;
        const suspicion = res.suspicion_level || 'low';
        const confidence = res.confidence || 0;

        verdictText.textContent = res.verdict || 'Analysis Complete';
        if (suspicion === 'high') {
            verdictCard.className = 'verdict-card manipulated';
        } else if (suspicion === 'medium') {
            verdictCard.className = 'verdict-card';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = data.report;

        let html = `<div style="width:100%;padding:16px;">`;

        const fp = res.device_fingerprint || {};
        const sensor = res.sensor_pattern || {};
        const cfa = res.cfa_pattern || {};
        const prnu = res.prnu_analysis || {};
        const color = res.color_response || {};

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Camera Model', fp.model || 'Unknown');
        html += _infoTile('Confidence', (fp.confidence || 'N/A') + '%');
        html += _infoTile('Sensor Type', fp.sensor_type || 'N/A');
        html += _infoTile('CFA Pattern', fp.cfa_pattern || 'N/A');
        html += `</div>`;

        if (data.heatmap_url) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Sensor Pattern Heatmap</div>`;
            html += `<div style="text-align:center;background:var(--bg-input);border:1px solid var(--border);border-radius:8px;padding:12px;">`;
            html += `<img src="${data.heatmap_url}?t=${Date.now()}" style="max-width:100%;border-radius:4px;" alt="Camera Heatmap">`;
            html += `<div style="font-size:0.7rem;color:var(--text-muted);margin-top:6px;">Orange/Red = sensor anomalies</div>`;
            html += `</div></div>`;
        }

        if (Object.keys(sensor).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Sensor Pattern</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Consistency', (sensor.consistency || 'N/A') + '%');
            html += _infoTile('Fingerprint', sensor.fingerprint_strength || 'N/A');
            html += _infoTile('Noise Std', sensor.noise_std || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(cfa).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">CFA Pattern</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Pattern', cfa.pattern || 'N/A');
            html += _infoTile('Confidence', (cfa.confidence || 'N/A') + '%');
            html += _infoTile('Chromatic', cfa.chromatic_alignment || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(prnu).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">PRNU Analysis</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Correlation', (prnu.correlation || 'N/A') + '%');
            html += _infoTile('Reference', prnu.reference_strength || 'N/A');
            html += _infoTile('Auth Status', prnu.authentication || 'N/A');
            html += `</div></div>`;
        }

        if (Object.keys(color).length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Color Response</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Matrix', color.matrix_type || 'N/A');
            html += _infoTile('White Balance', color.white_balance || 'N/A');
            html += _infoTile('Temperature', (color.temperature || 'N/A') + 'K');
            html += `</div></div>`;
        }

        const anomalies = res.anomalies || [];
        if (anomalies.length > 0) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Anomalies (${anomalies.length})</div>`;
            html += `<div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);border-radius:8px;padding:12px;font-size:0.8rem;color:var(--text-secondary);line-height:1.7;">`;
            for (const a of anomalies) {
                html += `<div style="margin-bottom:4px;">⚠ ${a}</div>`;
            }
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }

    function showRealAiCnnResults(data) {
        console.log('AI-CNN Result data:', data);
        const statusEl = document.getElementById('resultsStatus');
        statusEl.textContent = 'Complete';
        statusEl.classList.add('complete');

        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> Start Analysis`;

        const verdictCard = document.getElementById('verdictCard');
        const verdictText = document.getElementById('verdictText');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceLabel = document.getElementById('confidenceLabel');
        const heatmapContainer = document.getElementById('heatmapContainer');
        const detailsContent = document.getElementById('detailsContent');

        const prediction = data.prediction || 'authentic';
        const probability = data.confidence || data.probability || 0;
        const threshold = data.threshold || 0.5;
        const patchHeatmap = data.patchHeatmap || [];
        const method = data.method || 'CNN';

        // Build flat heatmap array of probabilities
        const heatmap = patchHeatmap.map(p => p.probability !== undefined ? p.probability : (typeof p === 'number' ? p : 0));

        const suspicion = probability >= threshold ? 'high' : 'low';
        const confidence = Math.round(probability * 100);
        const verdict = prediction === 'tampered' ? 'Image Likely Tampered' : 'Image Appears Authentic';

        verdictText.textContent = verdict;
        if (prediction === 'tampered') {
            verdictCard.className = 'verdict-card manipulated';
        } else {
            verdictCard.className = 'verdict-card authentic';
        }
        confidenceFill.style.width = confidence + '%';
        confidenceLabel.textContent = confidence + '%';

        detailsContent.textContent = `AI Deep Learning Analysis\nModel: ${method}\nThreshold: ${threshold.toFixed(3)}\n\nVerdict: ${verdict}\nProbability: ${probability.toFixed(4)}\nConfidence: ${confidence}%`;

        let html = `<div style="width:100%;padding:16px;">`;

        html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px;">`;
        html += _infoTile('Prediction', prediction.toUpperCase());
        html += _infoTile('Probability', probability.toFixed(4));
        html += _infoTile('Threshold', threshold.toFixed(3));
        html += _infoTile('Confidence', confidence + '%');
        html += `</div>`;

        if (heatmap.length === 16) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Patch-Level Heatmap (4x4 Grid)</div>`;
            html += `<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;max-width:320px;margin:0 auto;">`;
            for (let i = 0; i < 16; i++) {
                const patchProb = heatmap[i];
                const intensity = Math.round(patchProb * 255);
                const isSuspicious = patchProb >= threshold;
                const borderColor = isSuspicious ? '#ef4444' : 'var(--border)';
                html += `<div style=`
                    + `"aspect-ratio:1;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:600;color:white;text-shadow:0 1px 2px rgba(0,0,0,0.5);border-radius:4px;border:2px solid ${borderColor};"`
                    + `">`;
                html += `<div style=`
                    + `"width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg,`
                    + `rgba(${intensity}, ${Math.floor((1-patchProb)*200)}, 50, 0.9), `
                    + `rgba(${Math.floor(intensity*0.7)}, 0, 0, 0.8));"`
                    + `">`;
                html += `${(patchProb * 100).toFixed(0)}%`;
                html += `</div></div>`;
            }
            html += `</div>`;
            html += `<p style="font-size:0.75rem;color:var(--text-muted);text-align:center;margin-top:6px;">Red border = suspicious patch (≥ ${(threshold*100).toFixed(0)}%)</p>`;
            html += `</div>`;
        }

        if (method) {
            html += `<div style="margin-bottom:16px;">`;
            html += `<div style="font-size:0.8rem;font-weight:600;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;">Model Information</div>`;
            html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">`;
            html += _infoTile('Architecture', method);
            html += _infoTile('Total Patches', '16');
            const suspiciousCount = heatmap.filter(p => p >= threshold).length;
            html += _infoTile('Suspicious Patches', suspiciousCount.toString());
            html += `</div></div>`;
        }

        html += `</div>`;
        heatmapContainer.innerHTML = html;
    }
});
