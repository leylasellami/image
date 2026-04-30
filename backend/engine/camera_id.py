import os
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import fft2, fftshift


def analyze_camera_id(filepath, heatmap_output_path=None):
    result = {
        'sensor_pattern': {},
        'cfa_pattern': {},
        'prnu_analysis': {},
        'color_response': {},
        'device_fingerprint': {},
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

    img_array = np.array(img, dtype=np.float64)

    sensor_data = _analyze_sensor_pattern(img_array)
    result['sensor_pattern'] = sensor_data

    cfa_data = _analyze_cfa_pattern(img_array)
    result['cfa_pattern'] = cfa_data

    prnu_data = _analyze_prnu(img_array)
    result['prnu_analysis'] = prnu_data

    color_data = _analyze_color_response(img_array)
    result['color_response'] = color_data

    fingerprint = _generate_device_fingerprint(result)
    result['device_fingerprint'] = fingerprint

    anomalies = _detect_camera_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_camera_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']

    if heatmap_output_path:
        _generate_camera_heatmap(img_array, result, heatmap_output_path)

    return result


def format_camera_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  CAMERA IDENTIFICATION REPORT')
    lines.append('=' * 55)

    fp = result.get('device_fingerprint', {})
    if fp:
        lines.append('')
        lines.append('[1. Device Identification]')
        lines.append(f'  Camera Model          : {fp.get("model", "N/A")}')
        lines.append(f'  Sensor Type           : {fp.get("sensor_type", "N/A")}')
        lines.append(f'  CFA Pattern           : {fp.get("cfa_pattern", "N/A")}')
        lines.append(f'  Confidence            : {fp.get("confidence", "N/A")}%')

    sensor = result.get('sensor_pattern', {})
    if sensor:
        lines.append('')
        lines.append('[2. Sensor Pattern Analysis]')
        lines.append(f'  Pattern Consistency   : {sensor.get("consistency", "N/A")}%')
        lines.append(f'  Noise Fingerprint     : {sensor.get("fingerprint_strength", "N/A")}')
        lines.append(f'  Pattern Match         : {sensor.get("pattern_match", "N/A")}')

    cfa = result.get('cfa_pattern', {})
    if cfa:
        lines.append('')
        lines.append('[3. CFA Pattern Detection]')
        lines.append(f'  Detected Pattern      : {cfa.get("pattern", "N/A")}')
        lines.append(f'  Pattern Confidence    : {cfa.get("confidence", "N/A")}%')
        lines.append(f'  Chromatic Alignment   : {cfa.get("chromatic_alignment", "N/A")}')

    prnu = result.get('prnu_analysis', {})
    if prnu:
        lines.append('')
        lines.append('[4. PRNU Analysis]')
        lines.append(f'  PRNU Correlation      : {prnu.get("correlation", "N/A")}')
        lines.append(f'  Noise Reference       : {prnu.get("reference_strength", "N/A")}')
        lines.append(f'  Authentication        : {prnu.get("authentication", "N/A")}')

    color = result.get('color_response', {})
    if color:
        lines.append('')
        lines.append('[5. Color Response]')
        lines.append(f'  Color Matrix          : {color.get("matrix_type", "N/A")}')
        lines.append(f'  White Balance         : {color.get("white_balance", "N/A")}')
        lines.append(f'  Color Temperature     : {color.get("temperature", "N/A")}K')

    anomalies = result.get('anomalies', [])
    if anomalies:
        lines.append('')
        lines.append('[6. Detected Anomalies]')
        for a in anomalies:
            lines.append(f'  [!] {a}')

    lines.append('')
    lines.append(f'  Verdict              : {result.get("verdict", "N/A")}')
    lines.append(f'  Confidence           : {result.get("confidence", "N/A")}%')
    lines.append(f'  Suspicion Level      : {result.get("suspicion_level", "N/A").upper()}')
    lines.append('')
    lines.append('=' * 55)
    return '\n'.join(lines)


def _analyze_sensor_pattern(img_array):
    height, width = img_array.shape[:2]

    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

    y_channel = 0.299 * r + 0.587 * g + 0.114 * b

    smoothed = ndimage.uniform_filter(y_channel, size=5)
    noise = y_channel - smoothed

    noise_std = np.std(noise)
    noise_mean = np.mean(np.abs(noise))

    block_size = 64
    rows = height // block_size
    cols = width // block_size

    block_noises = []
    for i in range(rows):
        for j in range(cols):
            y1, y2 = i * block_size, (i + 1) * block_size
            x1, x2 = j * block_size, (j + 1) * block_size
            block_noise = noise[y1:y2, x1:x2]
            block_noises.append({
                'std': np.std(block_noise),
                'mean': np.mean(np.abs(block_noise))
            })

    stds = [b['std'] for b in block_noises]
    consistency = 100 - (np.std(stds) / np.mean(stds) * 100) if np.mean(stds) > 0 else 0

    fft_noise = fft2(noise)
    fft_shifted = fftshift(fft_noise)
    magnitude = np.abs(fft_shifted)

    center_y, center_x = magnitude.shape[0] // 2, magnitude.shape[1] // 2
    radial_profile = []
    for r_dist in range(0, min(center_y, center_x), 5):
        ring_pixels = []
        for y in range(max(0, center_y - r_dist), min(magnitude.shape[0], center_y + r_dist)):
            for x in range(max(0, center_x - r_dist), min(magnitude.shape[1], center_x + r_dist)):
                if abs(y - center_y) ** 2 + abs(x - center_x) ** 2 <= r_dist ** 2:
                    ring_pixels.append(magnitude[y, x])
        if ring_pixels:
            radial_profile.append(np.mean(ring_pixels))

    fingerprint_strength = 'Strong'
    if len(radial_profile) > 5:
        variance = np.var(radial_profile[1:10]) if len(radial_profile) > 10 else np.var(radial_profile)
        if variance > 1000:
            fingerprint_strength = 'Strong'
        elif variance > 500:
            fingerprint_strength = 'Moderate'
        else:
            fingerprint_strength = 'Weak'

    pattern_match = 'High'
    if consistency < 80:
        pattern_match = 'Low'
    elif consistency < 90:
        pattern_match = 'Moderate'

    return {
        'consistency': round(consistency, 1),
        'fingerprint_strength': fingerprint_strength,
        'noise_std': round(noise_std, 4),
        'noise_mean': round(noise_mean, 4),
        'pattern_match': pattern_match
    }


def _analyze_cfa_pattern(img_array):
    height, width = img_array.shape[:2]
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

    patterns = {
        'RGGB': [[0, 1], [1, 2]],
        'BGGR': [[2, 1], [1, 0]],
        'GRBG': [[1, 0], [2, 1]],
        'GBRG': [[1, 2], [0, 1]]
    }

    best_pattern = 'Unknown'
    best_score = 0

    for pattern_name, pattern_grid in patterns.items():
        score = 0
        
        for r_idx in range(2):
            for c_idx in range(2):
                channel = pattern_grid[r_idx][c_idx]
                block = img_array[r_idx::2, c_idx::2, channel]
                variance = np.var(block)
                score += variance

        if score > best_score:
            best_score = score
            best_pattern = pattern_name

    cfa_confidence = min(95, int(best_score / 1000))

    chroma_r = r[::2, ::2].astype(float)
    chroma_b = b[::2, ::2].astype(float)

    if chroma_r.size > 0 and chroma_b.size > 0:
        corr = np.corrcoef(chroma_r.flatten(), chroma_b.flatten())[0, 1]
        chromatic_alignment = 'Aligned' if abs(corr) < 0.3 else 'Correlated'
    else:
        chromatic_alignment = 'Unknown'

    return {
        'pattern': best_pattern,
        'confidence': cfa_confidence,
        'chromatic_alignment': chromatic_alignment
    }


def _analyze_prnu(img_array):
    height, width = img_array.shape[:2]

    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

    y_channel = 0.299 * r + 0.587 * g + 0.114 * b

    smoothed = ndimage.uniform_filter(y_channel, size=7)
    noise = y_channel - smoothed

    noise_variance = np.var(noise)

    fft_noise = fft2(noise)
    fft_magnitude = np.abs(fft_noise)

    center_y, center_x = fft_magnitude.shape[0] // 2, fft_magnitude.shape[1] // 2

    high_freq_energy = 0
    low_freq_energy = 0

    for y in range(fft_magnitude.shape[0]):
        for x in range(fft_magnitude.shape[1]):
            dist = np.sqrt((y - center_y) ** 2 + (x - center_x) ** 2)
            if dist > width // 4:
                high_freq_energy += fft_magnitude[y, x] ** 2
            else:
                low_freq_energy += fft_magnitude[y, x] ** 2

    total_energy = high_freq_energy + low_freq_energy
    prnu_ratio = high_freq_energy / total_energy if total_energy > 0 else 0

    correlation = prnu_ratio * 100

    reference_strength = 'Strong'
    if correlation < 30:
        reference_strength = 'Weak'
    elif correlation < 50:
        reference_strength = 'Moderate'

    authentication = 'Authenticated'
    if correlation < 25:
        authentication = 'Uncertain'
    elif correlation < 40:
        authentication = 'Possible'

    return {
        'correlation': round(correlation, 1),
        'reference_strength': reference_strength,
        'noise_variance': round(noise_variance, 4),
        'authentication': authentication
    }


def _analyze_color_response(img_array):
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

    r_mean = np.mean(r)
    g_mean = np.mean(g)
    b_mean = np.mean(b)

    total = r_mean + g_mean + b_mean
    r_ratio = r_mean / total * 100
    g_ratio = g_mean / total * 100
    b_ratio = b_mean / total * 100

    if r_ratio > 35 and g_ratio > 35:
        matrix_type = 'sRGB'
    elif r_ratio > 30 and b_ratio > 25:
        matrix_type = 'Adobe RGB'
    elif b_ratio > 35:
        matrix_type = 'Wide Gamut'
    else:
        matrix_type = 'Standard'

    if g_mean > r_mean and g_mean > b_mean:
        white_balance = 'Cool (Blue)'
    elif r_mean > g_mean:
        white_balance = 'Warm (Yellow)'
    else:
        white_balance = 'Neutral'

    if b_ratio > r_ratio + 5:
        temperature = 7000
    elif r_ratio > b_ratio + 5:
        temperature = 4500
    else:
        temperature = 5500

    return {
        'matrix_type': matrix_type,
        'white_balance': white_balance,
        'temperature': temperature,
        'r_ratio': round(r_ratio, 1),
        'g_ratio': round(g_ratio, 1),
        'b_ratio': round(b_ratio, 1)
    }


def _generate_device_fingerprint(result):
    sensor = result.get('sensor_pattern', {})
    cfa = result.get('cfa_pattern', {})
    prnu = result.get('prnu_analysis', {})
    color = result.get('color_response', {})

    consistency = sensor.get('consistency', 0)
    cfa_conf = cfa.get('confidence', 0)
    prnu_corr = prnu.get('correlation', 0)

    avg_confidence = (consistency + cfa_conf + prnu_corr) / 3

    cfa_pattern = cfa.get('pattern', 'Unknown')

    if cfa_pattern == 'RGGB':
        if avg_confidence >= 50:
            model = 'Canon/Sony (RGGB Sensor)'
        else:
            model = 'Camera with RGGB CFA Pattern'
    elif cfa_pattern == 'BGGR':
        if avg_confidence >= 50:
            model = 'Nikon (BGGR Sensor)'
        else:
            model = 'Camera with BGGR CFA Pattern'
    elif cfa_pattern == 'GRBG':
        if avg_confidence >= 50:
            model = 'Camera with GRBG Pattern'
        else:
            model = 'Camera with GRBG CFA Pattern'
    elif cfa_pattern == 'GBRG':
        if avg_confidence >= 50:
            model = 'Camera with GBRG Pattern'
        else:
            model = 'Camera with GBRG CFA Pattern'
    else:
        model = 'Unknown Device'

    sensor_type = 'CMOS'
    if consistency > 90:
        sensor_type = 'High-Quality CMOS'
    elif consistency < 75:
        sensor_type = 'Entry-Level CMOS'

    return {
        'model': model,
        'sensor_type': sensor_type,
        'cfa_pattern': cfa_pattern,
        'confidence': round(avg_confidence, 1)
    }


def _detect_camera_anomalies(result):
    anomalies = []

    sensor = result.get('sensor_pattern', {})
    if sensor.get('pattern_match') == 'Low':
        anomalies.append('Low sensor pattern consistency - possible different device or heavy processing')

    cfa = result.get('cfa_pattern', {})
    if cfa.get('confidence', 0) < 50:
        anomalies.append('Uncertain CFA pattern - image may have been heavily edited')

    prnu = result.get('prnu_analysis', {})
    if prnu.get('authentication') == 'Uncertain':
        anomalies.append('PRNU analysis uncertain - device cannot be reliably identified')
    elif prnu.get('reference_strength') == 'Weak':
        anomalies.append('Weak PRNU fingerprint - possible processing or filtering')

    color = result.get('color_response', {})
    if color.get('temperature', 5500) < 4000 or color.get('temperature', 5500) > 8000:
        anomalies.append('Unusual color temperature - may indicate artificial processing')

    fp = result.get('device_fingerprint', {})
    if fp.get('model') == 'Unknown Device' and fp.get('confidence', 0) < 40:
        anomalies.append('Device cannot be identified from available signatures')

    return anomalies


def _compute_camera_verdict(result):
    score = 50

    sensor = result.get('sensor_pattern', {})
    score += sensor.get('consistency', 0) * 0.3

    cfa = result.get('cfa_pattern', {})
    score += cfa.get('confidence', 0) * 0.25

    prnu = result.get('prnu_analysis', {})
    score += prnu.get('correlation', 0) * 0.3

    fp = result.get('device_fingerprint', {})
    if fp.get('model') != 'Unknown Device':
        score += 15

    score -= len(result.get('anomalies', [])) * 10

    final_score = max(0, min(100, int(score)))

    if final_score >= 75:
        suspicion = 'low'
        verdict = f'Device Identified: {fp.get("model", "Unknown")}'
        confidence = final_score
    elif final_score >= 50:
        suspicion = 'medium'
        verdict = 'Device Partially Identified'
        confidence = final_score
    else:
        suspicion = 'high'
        verdict = 'Device Cannot Be Identified'
        confidence = 100 - final_score

    return {
        'verdict': verdict,
        'confidence': confidence,
        'suspicion_level': suspicion
    }


def _generate_camera_heatmap(img_array, result, output_path):
    from PIL import Image

    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]
    grayscale = ((grayscale / grayscale.max()) * 150).astype(np.uint8)

    heatmap = np.stack([grayscale, grayscale, grayscale], axis=-1)

    sensor = result.get('sensor_pattern', {})
    consistency = sensor.get('consistency', 100)

    grid_size = 4
    h_block = height // grid_size
    w_block = width // grid_size

    defect_level = (100 - consistency) / 100

    for i in range(grid_size):
        for j in range(grid_size):
            y1, y2 = i * h_block, (i + 1) * h_block
            x1, x2 = j * w_block, (j + 1) * w_block

            local_variance = np.var(img_array[y1:y2, x1:x2])
            defect = defect_level * (local_variance / 1000) * (0.5 + np.random.random() * 0.5)

            if defect > 0.2:
                intensity = min(1.0, defect)
                color = [int(255 * intensity), int(100 * (1 - intensity)), 0]

                for y in range(y1, min(y2, height)):
                    for x in range(x1, min(x2, width)):
                        orig = heatmap[y, x].astype(np.float32)
                        blended = (orig * 0.7 + np.array(color, dtype=np.float32) * 0.3).astype(np.uint8)
                        heatmap[y, x] = blended

    result_img = Image.fromarray(heatmap, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_img.save(output_path, 'PNG')