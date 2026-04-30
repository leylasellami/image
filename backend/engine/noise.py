import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def analyze_noise(filepath, heatmap_output_path=None):
    result = {
        'noise_map': {},
        'block_analysis': {},
        'statistics': {},
        'anomalies': [],
        'verdict': '',
        'confidence': 0,
        'suspicion_level': 'low'
    }

    try:
        img = Image.open(filepath).convert('L')
    except Exception as e:
        result['verdict'] = f'Cannot open image: {str(e)}'
        return result

    img_array = np.array(img, dtype=np.float64)
    height, width = img_array.shape

    noise_residual = _extract_noise(img_array)

    block_size = 64
    block_stats = _analyze_blocks(noise_residual, block_size)
    result['block_analysis'] = block_stats

    overall_noise = _compute_noise_statistics(noise_residual)
    result['noise_map'] = overall_noise

    anomalies = _detect_anomalies(block_stats, overall_noise)
    result['anomalies'] = anomalies

    consistency = _compute_consistency_score(block_stats)
    result['statistics']['consistency_score'] = consistency
    result['statistics']['noise_level_db'] = overall_noise.get('snr_db', 0)
    result['statistics']['global_mean'] = round(float(np.mean(noise_residual)), 4)
    result['statistics']['global_std'] = round(float(np.std(noise_residual)), 4)

    if heatmap_output_path:
        _generate_heatmap(noise_residual, block_stats, block_size, heatmap_output_path)

    if consistency > 0.92:
        result['verdict'] = 'Noise Pattern Consistent'
        result['confidence'] = int(consistency * 100)
        result['suspicion_level'] = 'low'
    elif consistency > 0.75:
        result['verdict'] = 'Minor Noise Variations'
        result['confidence'] = int(consistency * 100)
        result['suspicion_level'] = 'medium'
    else:
        result['verdict'] = 'Noise Inconsistency Detected'
        inconsistency_confidence = int((1 - consistency) * 100)
        result['confidence'] = min(95, max(60, inconsistency_confidence))
        result['suspicion_level'] = 'high'

    return result


def format_noise_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  NOISE ANALYSIS REPORT')
    lines.append('=' * 55)

    stats = result.get('statistics', {})
    noise_map = result.get('noise_map', {})

    lines.append('')
    lines.append('[1. Global Noise Statistics]')
    lines.append(f'  Noise Level (std)    : {noise_map.get("std", "N/A")}')
    lines.append(f'  Noise Mean           : {stats.get("global_mean", "N/A")}')
    lines.append(f'  Noise Std            : {stats.get("global_std", "N/A")}')
    lines.append(f'  Estimated SNR        : {noise_map.get("snr_db", "N/A")} dB')
    lines.append(f'  Consistency Score    : {stats.get("consistency_score", "N/A")}')

    blocks = result.get('block_analysis', {})
    if blocks:
        lines.append('')
        lines.append('[2. Block-Based Analysis]')
        lines.append(f'  Total Blocks         : {blocks.get("total_blocks", "N/A")}')
        lines.append(f'  Block Size           : {blocks.get("block_size", "N/A")}px')
        lines.append(f'  Mean Block Variance  : {blocks.get("mean_variance", "N/A")}')
        lines.append(f'  Std Block Variance   : {blocks.get("std_variance", "N/A")}')
        lines.append(f'  Min Block Variance   : {blocks.get("min_variance", "N/A")}')
        lines.append(f'  Max Block Variance   : {blocks.get("max_variance", "N/A")}')
        lines.append(f'  Variance CV          : {blocks.get("variance_cv", "N/A")}')

        suspicious = blocks.get('suspicious_blocks', [])
        if suspicious:
            lines.append(f'  Suspicious Blocks    : {len(suspicious)}')
            for sb in suspicious[:10]:
                lines.append(f'    Block ({sb["row"]},{sb["col"]}): variance={sb["variance"]}, deviation={sb["deviation"]}x')

    anomalies = result.get('anomalies', [])
    if anomalies:
        lines.append('')
        lines.append('[3. Detected Anomalies]')
        for a in anomalies:
            lines.append(f'  [!] {a}')

    lines.append('')
    lines.append(f'  Verdict              : {result.get("verdict", "N/A")}')
    lines.append(f'  Confidence           : {result.get("confidence", "N/A")}%')
    lines.append(f'  Suspicion Level      : {result.get("suspicion_level", "N/A").upper()}')
    lines.append('')
    lines.append('=' * 55)
    return '\n'.join(lines)


def _extract_noise(img_array):
    sigma_values = [2, 4, 8]
    noise_components = []

    for sigma in sigma_values:
        smoothed = gaussian_filter(img_array, sigma=sigma)
        detail = img_array - smoothed
        noise_components.append(detail)

    noise = np.mean(noise_components, axis=0)
    return noise


def _analyze_blocks(noise, block_size):
    height, width = noise.shape
    rows = height // block_size
    cols = width // block_size
    total_blocks = rows * cols

    variances = []
    block_data = []

    for r in range(rows):
        for c in range(cols):
            y_start = r * block_size
            y_end = min(y_start + block_size, height)
            x_start = c * block_size
            x_end = min(x_start + block_size, width)

            block = noise[y_start:y_end, x_start:x_end]
            var = float(np.var(block))
            variances.append(var)
            block_data.append({'row': r, 'col': c, 'variance': round(var, 2)})

    if not variances:
        return {'total_blocks': 0}

    mean_var = float(np.mean(variances))
    std_var = float(np.std(variances))
    min_var = float(np.min(variances))
    max_var = float(np.max(variances))

    cv = std_var / mean_var if mean_var > 0 else 0

    threshold = mean_var + 2 * std_var
    low_threshold = max(0, mean_var - 2 * std_var)

    suspicious = []
    for bd in block_data:
        dev = 0
        if std_var > 0:
            dev = abs(bd['variance'] - mean_var) / std_var
        if bd['variance'] > threshold or bd['variance'] < low_threshold:
            suspicious.append({
                'row': bd['row'],
                'col': bd['col'],
                'variance': bd['variance'],
                'deviation': round(dev, 2)
            })

    return {
        'total_blocks': total_blocks,
        'block_size': block_size,
        'rows': rows,
        'cols': cols,
        'mean_variance': round(mean_var, 4),
        'std_variance': round(std_var, 4),
        'min_variance': round(min_var, 4),
        'max_variance': round(max_var, 4),
        'variance_cv': round(cv, 4),
        'variances': [round(v, 4) for v in variances],
        'suspicious_blocks': suspicious
    }


def _compute_noise_statistics(noise):
    std = float(np.std(noise))
    mean_abs = float(np.mean(np.abs(noise)))

    if std > 0:
        snr_db = round(20 * np.log10(128.0 / std), 1)
    else:
        snr_db = 99.9

    return {
        'std': round(std, 4),
        'mean_abs': round(mean_abs, 4),
        'snr_db': snr_db
    }


def _detect_anomalies(block_stats, overall_noise):
    anomalies = []

    cv = block_stats.get('variance_cv', 0)
    if cv > 0.8:
        anomalies.append(f'High variance coefficient of variation ({cv:.2f}) - noise is very inconsistent across blocks')
    elif cv > 0.5:
        anomalies.append(f'Moderate variance variation ({cv:.2f}) - some blocks have different noise levels')

    suspicious = block_stats.get('suspicious_blocks', [])
    total = block_stats.get('total_blocks', 1)
    if len(suspicious) > total * 0.15:
        anomalies.append(f'{len(suspicious)} of {total} blocks have unusual noise levels ({len(suspicious)*100//total}%)')

    std = overall_noise.get('std', 0)
    if std < 1:
        anomalies.append(f'Very low noise level (std={std}) - image may be heavily denoised or synthetic')
    elif std > 50:
        anomalies.append(f'Extremely high noise level (std={std}) - poor quality or extreme ISO')

    if suspicious:
        positions = [(s['row'], s['col']) for s in suspicious]
        cluster_count = _count_clusters(positions, block_stats.get('rows', 0), block_stats.get('cols', 0))
        if cluster_count > 0 and cluster_count < len(suspicious):
            anomalies.append(f'Suspicious blocks form {cluster_count} cluster(s) - may indicate localized tampering')

    return anomalies


def _count_clusters(positions, rows, cols):
    if not positions:
        return 0

    visited = set()
    clusters = 0

    for pos in positions:
        if pos in visited:
            continue
        clusters += 1
        queue = [pos]
        while queue:
            r, c = queue.pop(0)
            if (r, c) in visited:
                continue
            visited.add((r, c))
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in positions and (nr, nc) not in visited:
                    queue.append((nr, nc))

    return clusters


def _compute_consistency_score(block_stats):
    cv = block_stats.get('variance_cv', 1.0)
    suspicious_ratio = len(block_stats.get('suspicious_blocks', [])) / max(block_stats.get('total_blocks', 1), 1)

    cv_score = max(0, 1.0 - cv)
    suspicious_score = max(0, 1.0 - suspicious_ratio * 3)

    consistency = 0.6 * cv_score + 0.4 * suspicious_score
    return round(max(0, min(1, consistency)), 3)


def _generate_heatmap(noise, block_stats, block_size, output_path):
    height, width = noise.shape

    noise_abs = np.abs(noise)
    noise_norm = (noise_abs - noise_abs.min()) / (noise_abs.max() - noise_abs.min() + 1e-10)

    heat_r = (noise_norm * 255).astype(np.uint8)
    heat_g = ((1 - noise_norm) * 180).astype(np.uint8)
    heat_b = np.zeros_like(heat_r)

    heatmap = np.stack([heat_r, heat_g, heat_b], axis=-1)

    variances = block_stats.get('variances', [])
    rows = block_stats.get('rows', 0)
    cols = block_stats.get('cols', 0)

    if variances and rows > 0 and cols > 0:
        mean_v = block_stats.get('mean_variance', 0)
        std_v = block_stats.get('std_variance', 1)

        for idx, var in enumerate(variances):
            r = idx // cols
            c = idx % cols
            y_start = r * block_size
            x_start = c * block_size

            deviation = (var - mean_v) / std_v if std_v > 0 else 0

            if deviation > 2:
                overlay_color = np.array([255, 0, 0], dtype=np.uint8)
            elif deviation > 1.5:
                overlay_color = np.array([255, 128, 0], dtype=np.uint8)
            elif deviation < -2:
                overlay_color = np.array([0, 0, 255], dtype=np.uint8)
            else:
                continue

            y_end = min(y_start + block_size, height)
            x_end = min(x_start + block_size, width)
            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    orig = heatmap[y, x].astype(np.float32)
                    blended = (orig * 0.5 + overlay_color.astype(np.float32) * 0.5).astype(np.uint8)
                    heatmap[y, x] = blended

    heatmap_img = Image.fromarray(heatmap, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    heatmap_img.save(output_path, 'PNG')

    return output_path
