import os
import numpy as np
from PIL import Image
from scipy import fftpack


def analyze_jpeg_compression(filepath, heatmap_output_path=None):
    result = {
        'compression_analysis': {},
        'quality_estimation': {},
        'double_compression': {},
        'block_artifacts': {},
        'anomalies': [],
        'verdict': '',
        'confidence': 0,
        'suspicion_level': 'low'
    }

    try:
        img = Image.open(filepath).convert('RGB')
    except Exception as e:
        result['verdict'] = f'Cannot open image: {str(e)}'
        return result

    with open(filepath, 'rb') as f:
        header = f.read(2)
    if header != b'\xff\xd8':
        result['verdict'] = 'Not a JPEG image'
        result['suspicion_level'] = 'info'
        return result

    result['compression_analysis'] = _analyze_compression_artifacts(img)
    result['quality_estimation'] = _estimate_quality(img)
    result['double_compression'] = _detect_double_compression(img)
    result['block_artifacts'] = _analyze_block_artifacts(img)

    anomalies = _detect_jpeg_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']

    if heatmap_output_path:
        _generate_compression_heatmap(img, result, heatmap_output_path)

    return result


def format_jpeg_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  JPEG COMPRESSION ANALYSIS REPORT')
    lines.append('=' * 55)

    quality = result.get('quality_estimation', {})
    if quality:
        lines.append('')
        lines.append('[1. Quality Estimation]')
        lines.append(f'  Estimated Quality    : {quality.get("quality_percent", "N/A")}%')
        lines.append(f'  Quality Level       : {quality.get("quality_level", "N/A")}')
        lines.append(f'  Average Quantization: {quality.get("avg_quantization", "N/A")}')

    double_comp = result.get('double_compression', {})
    if double_comp:
        lines.append('')
        lines.append('[2. Double Compression Detection]')
        lines.append(f'  Double Compression  : {double_comp.get("detected", "N/A")}')
        if double_comp.get('detected'):
            lines.append(f'  Confidence          : {double_comp.get("confidence", "N/A")}%')
            lines.append(f'  Evidence            : {double_comp.get("evidence", "N/A")}')
        lines.append(f'  Histogram Analysis   : {double_comp.get("histogram_pattern", "N/A")}')

    block = result.get('block_artifacts', {})
    if block:
        lines.append('')
        lines.append('[3. Block Artifact Analysis]')
        lines.append(f'  8x8 Block Pattern   : {block.get("block_pattern_detected", "N/A")}')
        lines.append(f'  DCT Energy Ratio     : {block.get("dct_energy_ratio", "N/A")}')
        lines.append(f'  Blocking Strength    : {block.get("blocking_strength", "N/A")}')
        lines.append(f'  Quantization Visibility: {block.get("quantization_visibility", "N/A")}')

    comp = result.get('compression_analysis', {})
    if comp:
        lines.append('')
        lines.append('[4. Compression Artifacts]')
        lines.append(f'  Compression Ratio    : {comp.get("compression_ratio", "N/A")}:1')
        lines.append(f'  Estimated File Size  : {comp.get("estimated_raw_size", "N/A")}')
        lines.append(f'  Actual File Size     : {comp.get("actual_file_size", "N/A")}')

    anomalies = result.get('anomalies', [])
    if anomalies:
        lines.append('')
        lines.append('[5. Detected Anomalies]')
        for a in anomalies:
            lines.append(f'  [!] {a}')

    lines.append('')
    lines.append(f'  Verdict              : {result.get("verdict", "N/A")}')
    lines.append(f'  Confidence           : {result.get("confidence", "N/A")}%')
    lines.append(f'  Suspicion Level      : {result.get("suspicion_level", "N/A").upper()}')
    lines.append('')
    lines.append('=' * 55)
    return '\n'.join(lines)


def _estimate_quality(img):
    img_array = np.array(img, dtype=np.float64)

    ycrcb = _rgb_to_ycrcb(img_array)
    y_channel = ycrcb[:, :, 0]

    height, width = y_channel.shape
    h8 = height - (height % 8)
    w8 = width - (width % 8)
    y_cropped = y_channel[:h8, :w8]

    blocks_h = h8 // 8
    blocks_w = w8 // 8

    quantization_estimate = []
    block_dct_values = []

    for i in range(min(blocks_h, 20)):
        for j in range(min(blocks_w, 20)):
            block = y_cropped[i*8:(i+1)*8, j*8:(j+1)*8]

            dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')

            quantized = np.round(dct_block / (np.ones((8,8)) * 8 + np.eye(8) * 2))
            quantized[quantized == 0] = 1
            avg_q = np.mean(np.abs(quantized))

            quantization_estimate.append(avg_q)
            block_dct_values.append(dct_block)

    avg_q = np.mean(quantization_estimate) if quantization_estimate else 50

    quality_map = [
        (5, 100, 'Lossless/RAW'),
        (8, 95, 'Excellent'),
        (12, 90, 'Very Good'),
        (18, 85, 'Good'),
        (25, 80, 'Good'),
        (35, 70, 'Medium'),
        (50, 60, 'Medium'),
        (70, 50, 'Low'),
        (100, 30, 'Very Low'),
    ]

    quality_level = 'Unknown'
    quality_percent = 50

    for threshold, quality, level in quality_map:
        if avg_q <= threshold:
            quality_percent = quality
            quality_level = level
            break

    return {
        'quality_percent': quality_percent,
        'quality_level': quality_level,
        'avg_quantization': round(avg_q, 2),
        'dct_coefficient_avg': round(np.mean([np.mean(np.abs(d)) for d in block_dct_values]), 2) if block_dct_values else 0
    }


def _detect_double_compression(img):
    img_array = np.array(img, dtype=np.float64)
    ycrcb = _rgb_to_ycrcb(img_array)
    y_channel = ycrcb[:, :, 0]

    height, width = y_channel.shape
    h8 = height - (height % 8)
    w8 = width - (width % 8)
    y_cropped = y_channel[:h8, :w8]

    histogram = _compute_histogram_with_alignment(y_cropped)

    peak_at_0 = histogram[0] if len(histogram) > 0 else 0
    total = sum(histogram)
    zero_ratio = peak_at_0 / total if total > 0 else 0

    block_variances = []
    blocks_h = h8 // 8
    blocks_w = w8 // 8

    for i in range(blocks_h):
        for j in range(blocks_w):
            block = y_cropped[i*8:(i+1)*8, j*8:(j+1)*8]
            block_variances.append(np.var(block))

    variance_std = np.std(block_variances) if block_variances else 0
    variance_mean = np.mean(block_variances) if block_variances else 0
    cv = variance_std / variance_mean if variance_mean > 0 else 0

    double_compressed = False
    confidence = 0
    evidence = 'No evidence of double compression'

    if zero_ratio < 0.15 and zero_ratio > 0.02:
        double_compressed = True
        confidence = 60
        evidence = 'Histogram shows periodic patterns'

    if cv > 0.5:
        double_compressed = True
        confidence = max(confidence, 70)
        evidence = 'High block variance inconsistency'

    aligned_histogram = _check_histogram_alignment(histogram)
    if aligned_histogram:
        double_compressed = True
        confidence = max(confidence, 80)
        evidence = 'Histogram aligned to 8x8 block boundaries'

    histogram_pattern = 'Normal'
    if zero_ratio < 0.05:
        histogram_pattern = 'Suspiciously uniform (may indicate recompression)'
    elif double_compressed:
        histogram_pattern = 'Signs of recompression detected'

    return {
        'detected': double_compressed,
        'confidence': confidence,
        'evidence': evidence,
        'zero_stuffing_ratio': round(zero_ratio, 4),
        'block_variance_cv': round(cv, 4),
        'histogram_pattern': histogram_pattern
    }


def _analyze_block_artifacts(img):
    img_array = np.array(img, dtype=np.float64)
    ycrcb = _rgb_to_ycrcb(img_array)
    y_channel = ycrcb[:, :, 0]

    height, width = y_channel.shape
    h8 = height - (height % 8)
    w8 = width - (width % 8)
    y_cropped = y_channel[:h8, :w8]

    horizontal_edges = []
    vertical_edges = []

    for i in range(0, h8, 8):
        row_diff = y_cropped[i, :] - np.roll(y_cropped[i, :], 1)
        horizontal_edges.extend(row_diff[1:].tolist())

    for j in range(0, w8, 8):
        col_diff = y_cropped[:, j] - np.roll(y_cropped[:, j], 1)
        vertical_edges.extend(col_diff[1:].tolist())

    h_var = np.std(horizontal_edges) if horizontal_edges else 0
    v_var = np.std(vertical_edges) if vertical_edges else 0

    block_pattern_detected = (h_var + v_var) / 2 > 1.0

    total_energy = 0
    dct_energy = 0
    for i in range(min(h8 // 8, 10)):
        for j in range(min(w8 // 8, 10)):
            block = y_cropped[i*8:(i+1)*8, j*8:(j+1)*8]
            dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
            total_energy += np.sum(block ** 2)
            dct_energy += np.sum(dct_block ** 2)

    energy_ratio = dct_energy / total_energy if total_energy > 0 else 1.0

    blocking_strength = round((h_var + v_var) / 2, 3)

    quantization_visibility = 'Low'
    if blocking_strength > 5:
        quantization_visibility = 'High'
    elif blocking_strength > 2:
        quantization_visibility = 'Medium'

    return {
        'block_pattern_detected': 'Yes' if block_pattern_detected else 'No',
        'horizontal_variance': round(h_var, 3),
        'vertical_variance': round(v_var, 3),
        'dct_energy_ratio': round(energy_ratio, 3),
        'blocking_strength': blocking_strength,
        'quantization_visibility': quantization_visibility
    }


def _analyze_compression_artifacts(img):
    file_size = os.path.getsize(img.filename) if hasattr(img, 'filename') else 0

    width, height = img.size
    bpp = 24
    raw_size = width * height * bpp / 8

    compression_ratio = raw_size / file_size if file_size > 0 else 1

    file_size_str = f"{file_size / 1024:.1f} KB"
    raw_size_str = f"{raw_size / 1024:.1f} KB"

    return {
        'compression_ratio': round(compression_ratio, 1),
        'actual_file_size': file_size_str,
        'estimated_raw_size': raw_size_str
    }


def _detect_jpeg_anomalies(result):
    anomalies = []

    double_comp = result.get('double_compression', {})
    if double_comp.get('detected'):
        anomalies.append(f'Double compression detected ({double_comp.get("confidence")}% confidence)')
        anomalies.append(f'Evidence: {double_comp.get("evidence")}')

    quality = result.get('quality_estimation', {})
    if quality.get('quality_percent', 100) > 97:
        anomalies.append('Extremely high quality - may indicate original/uncompressed source')
    elif quality.get('quality_percent', 100) < 20:
        anomalies.append('Very low quality JPEG - heavy compression artifacts present')

    block = result.get('block_artifacts', {})
    if block.get('blocking_strength', 0) > 8:
        anomalies.append('Strong blocking artifacts - indicates low quality JPEG')
    elif block.get('blocking_strength', 0) < 1:
        anomalies.append('Minimal blocking artifacts - may be high quality or non-JPEG')

    q_level = quality.get('quality_level', '')
    if q_level in ['Very Low', 'Low'] and not double_comp.get('detected'):
        anomalies.append('Low quality JPEG without detectable recompression (original low quality)')

    return anomalies


def _compute_verdict(result):
    score = 0
    reasons = []

    double_comp = result.get('double_compression', {})
    if double_comp.get('detected'):
        score += double_comp.get('confidence', 0) * 0.4
        reasons.append('double compression detected')

    quality = result.get('quality_estimation', {})
    q_percent = quality.get('quality_percent', 50)
    if q_percent < 30:
        score += 20
        reasons.append('very low quality')
    elif q_percent > 95:
        score += 10
        reasons.append('unusually high quality')

    block = result.get('block_artifacts', {})
    if block.get('blocking_strength', 0) > 5:
        score += 15
        reasons.append('heavy blocking artifacts')

    anomalies_count = len(result.get('anomalies', []))
    score += anomalies_count * 5

    if score >= 50:
        suspicion = 'high'
        verdict = 'Compression Manipulation Detected'
        confidence = min(95, int(score))
    elif score >= 25:
        suspicion = 'medium'
        verdict = 'Suspicious Compression Patterns'
        confidence = min(85, int(score))
    else:
        if double_comp.get('detected'):
            suspicion = 'medium'
            verdict = 'Single Compression with Anomalies'
            confidence = 60
        else:
            suspicion = 'low'
            verdict = 'Normal JPEG Compression'
            confidence = min(90, 100 - int(score))

    return {
        'verdict': verdict,
        'confidence': confidence,
        'suspicion_level': suspicion,
        'reasons': reasons
    }


def _generate_compression_heatmap(img, result, output_path):
    from PIL import Image, ImageDraw

    img_array = np.array(img.convert('RGB'))

    height, width = _rgb_to_ycrcb(img_array).shape[:2]

    heatmap = np.zeros((height, width, 3), dtype=np.uint8)

    block_data = result.get('block_artifacts', {})
    double_comp = result.get('double_compression', {})

    h8 = height - (height % 8)
    w8 = width - (width % 8)

    block_intensity = np.zeros((h8 // 8, w8 // 8))

    if double_comp.get('detected'):
        block_intensity += 100

    if block_data.get('blocking_strength', 0) > 3:
        high_strength = min(255, int(block_data.get('blocking_strength', 0) * 30))
        block_intensity += high_strength

    for i in range(h8 // 8):
        for j in range(w8 // 8):
            intensity = int(block_intensity[i, j])
            if intensity > 50:
                if intensity > 150:
                    color = [255, 0, 0]
                elif intensity > 100:
                    color = [255, 128, 0]
                else:
                    color = [255, 255, 0]
            else:
                intensity_normalized = intensity / 50.0
                color = [int(255 * intensity_normalized), int(255 * (1 - intensity_normalized * 0.5)), 0]

            y_start, y_end = i * 8, (i + 1) * 8
            x_start, x_end = j * 8, (j + 1) * 8

            for y in range(y_start, min(y_end, height)):
                for x in range(x_start, min(x_end, width)):
                    heatmap[y, x] = color

    overlay = (img_array * 0.5 + heatmap * 0.5).astype(np.uint8)

    result_img = Image.fromarray(overlay, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_img.save(output_path, 'PNG')


def _rgb_to_ycrcb(rgb_array):
    r = rgb_array[:, :, 0]
    g = rgb_array[:, :, 1]
    b = rgb_array[:, :, 2]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = 128 + 0.5 * r - 0.419 * g - 0.081 * b
    cb = 128 - 0.299 * r - 0.587 * g + 0.886 * b

    return np.stack([y, cr, cb], axis=-1)


def _compute_histogram_with_alignment(image):
    hist = [0] * 256
    for row in image:
        for val in row:
            v = int(np.clip(val, 0, 255))
            hist[v] += 1
    return hist


def _check_histogram_alignment(histogram):
    if len(histogram) < 256:
        return False

    peaks = []
    for i in range(1, 255):
        if histogram[i] > histogram[i-1] and histogram[i] > histogram[i+1]:
            peaks.append(i)

    if len(peaks) < 2:
        return False

    for i in range(len(peaks) - 1):
        diff = peaks[i+1] - peaks[i]
        if diff in [1, 2, 3, 4]:
            return True

    return False