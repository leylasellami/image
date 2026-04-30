import os
import numpy as np
from PIL import Image


def analyze_ela(filepath, quality=95, heatmap_output_path=None):
    result = {
        'ela_analysis': {},
        'regions': [],
        'anomalies': [],
        'verdict': '',
        'confidence': 0,
        'suspicion_level': 'low'
    }

    try:
        img = Image.open(filepath)
    except Exception as e:
        result['verdict'] = f'Cannot open image: {str(e)}'
        return result

    result['ela_analysis'] = _perform_ela_analysis(img, quality)

    if 'error_map' in result['ela_analysis']:
        del result['ela_analysis']['error_map']

    blocks = _analyze_ela_blocks(result['ela_analysis'])
    result['regions'] = blocks['regions']
    result['high_error_regions'] = blocks['high_error_regions']

    anomalies = _detect_ela_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_ela_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']

    if heatmap_output_path:
        _generate_ela_heatmap(result['ela_analysis'], blocks, heatmap_output_path)

    return result


def format_ela_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  ERROR LEVEL ANALYSIS REPORT')
    lines.append('=' * 55)

    ela = result.get('ela_analysis', {})
    if ela:
        lines.append('')
        lines.append('[1. ELA Statistics]')
        lines.append(f'  Re-save Quality    : {ela.get("quality", "N/A")}%')
        lines.append(f'  Mean Error         : {ela.get("mean_error", "N/A")}')
        lines.append(f'  Max Error          : {ela.get("max_error", "N/A")}')
        lines.append(f'  Std Deviation       : {ela.get("std_error", "N/A")}')
        lines.append(f'  Error Threshold     : {ela.get("threshold", "N/A")}')
        lines.append(f'  High Error Pixels   : {ela.get("high_error_pixels", "N/A")} ({ela.get("high_error_percent", "N/A")}%)')

    regions = result.get('regions', [])
    if regions:
        lines.append('')
        lines.append('[2. Anomalous Regions]')
        lines.append(f'  Total Regions       : {len(regions)}')
        for r in regions[:10]:
            lines.append(f'    - {r}')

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


def _perform_ela_analysis(img, quality):
    temp_path = os.path.join(os.path.dirname(img.filename) if hasattr(img, 'filename') and img.filename else '/tmp', 'ela_temp.jpg')
    
    try:
        img.save(temp_path, 'JPEG', quality=quality)
        saved_img = Image.open(temp_path)
        
        original_array = np.array(img.convert('RGB'), dtype=np.float64)
        saved_array = np.array(saved_img.convert('RGB'), dtype=np.float64)
        
        error = np.abs(original_array - saved_array)
        
        mean_error = float(np.mean(error))
        max_error = float(np.max(error))
        std_error = float(np.std(error))
        
        threshold = mean_error + 2 * std_error
        high_error_mask = error > threshold
        high_error_pixels = int(np.sum(high_error_mask))
        total_pixels = error.size
        high_error_percent = round(high_error_pixels / total_pixels * 100, 2) if total_pixels > 0 else 0
        
        try:
            os.remove(temp_path)
        except:
            pass
        
        return {
            'quality': quality,
            'mean_error': round(mean_error, 4),
            'max_error': round(max_error, 4),
            'std_error': round(std_error, 4),
            'threshold': round(threshold, 4),
            'high_error_pixels': high_error_pixels,
            'high_error_percent': high_error_percent,
            'error_map': (error * 10).astype(np.uint8)
        }
    except Exception as e:
        return {
            'quality': quality,
            'error': str(e),
            'mean_error': 0,
            'max_error': 0,
            'std_error': 0,
            'threshold': 0,
            'high_error_pixels': 0,
            'high_error_percent': 0
        }


def _analyze_ela_blocks(ela_data):
    error_map = ela_data.get('error_map')
    if error_map is None:
        return {'regions': [], 'high_error_regions': []}

    height, width = error_map.shape[:2]
    block_size = 64

    regions = []
    high_error_regions = []

    rows = height // block_size
    cols = width // block_size

    for i in range(rows):
        for j in range(cols):
            y_start = i * block_size
            y_end = min(y_start + block_size, height)
            x_start = j * block_size
            x_end = min(x_start + block_size, width)

            block = error_map[y_start:y_end, x_start:x_end]
            mean_error = float(np.mean(block))
            max_error = float(np.max(block))

            if mean_error > 15:
                regions.append(f'Block ({i},{j}): mean={mean_error:.1f}, max={max_error:.1f}')
                
                if mean_error > 25:
                    high_error_regions.append({
                        'row': i,
                        'col': j,
                        'mean_error': round(mean_error, 2),
                        'max_error': round(max_error, 2)
                    })

    return {
        'regions': regions,
        'high_error_regions': high_error_regions
    }


def _detect_ela_anomalies(result):
    anomalies = []

    ela = result.get('ela_analysis', {})
    if not ela:
        return anomalies

    mean_error = ela.get('mean_error', 0)
    max_error = ela.get('max_error', 0)
    high_error_percent = ela.get('high_error_percent', 0)

    if max_error > 50:
        anomalies.append(f'Very high error levels detected (max={max_error:.1f}) - significant modification suspected')

    if high_error_percent > 5:
        anomalies.append(f'{high_error_percent}% of pixels have high error - indicates potential modification')
    elif high_error_percent > 2:
        anomalies.append(f'{high_error_percent}% of pixels show elevated error - may indicate selective editing')

    if mean_error > 20:
        anomalies.append(f'Mean error ({mean_error:.1f}) is unusually high - image may have been heavily edited')

    high_regions = result.get('high_error_regions', [])
    if len(high_regions) > 10:
        anomalies.append(f'{len(high_regions)} high-error blocks detected - widespread modification')

    if len(high_regions) >= 2 and len(high_regions) <= 5:
        anomalies.append(f'{len(high_regions)} localized high-error regions - possible object insertion or painting')

    clusters = _detect_region_clusters(high_regions)
    if clusters > 1:
        anomalies.append(f'Detected {clusters} separate regions of modification')

    return anomalies


def _detect_region_clusters(regions):
    if not regions:
        return 0
    return len(regions)


def _compute_ela_verdict(result):
    score = 0

    ela = result.get('ela_analysis', {})
    mean_error = ela.get('mean_error', 0)
    high_error_percent = ela.get('high_error_percent', 0)
    max_error = ela.get('max_error', 0)

    if high_error_percent > 5:
        score += 40
    elif high_error_percent > 2:
        score += 20

    if max_error > 50:
        score += 30
    elif max_error > 30:
        score += 15

    if mean_error > 20:
        score += 20
    elif mean_error > 10:
        score += 10

    score += len(result.get('high_error_regions', [])) * 5
    score += len(result.get('anomalies', [])) * 5

    if score >= 50:
        suspicion = 'high'
        verdict = 'Modification Detected'
        confidence = min(95, score)
    elif score >= 20:
        suspicion = 'medium'
        verdict = 'Suspicious Regions Found'
        confidence = min(85, 50 + score)
    else:
        suspicion = 'low'
        verdict = 'Uniform Error Levels'
        confidence = min(90, 100 - score)

    return {
        'verdict': verdict,
        'confidence': confidence,
        'suspicion_level': suspicion
    }


def _generate_ela_heatmap(ela_data, blocks, output_path):
    from PIL import Image

    error_map = ela_data.get('error_map')
    if error_map is None:
        return

    height, width = error_map.shape[:2]

    if len(error_map.shape) == 3:
        error_gray = np.mean(error_map, axis=2)
    else:
        error_gray = error_map.astype(np.float64)

    heatmap = np.zeros((height, width, 3), dtype=np.uint8)

    e = error_gray
    low_mask = e < 10
    mid1_mask = (e >= 10) & (e < 25)
    mid2_mask = (e >= 25) & (e < 50)
    high_mask = e >= 50

    heatmap[low_mask] = [0, 50, 0]

    intensity = (e - 10) / 15
    intensity = np.clip(intensity, 0, 1)
    heatmap[mid1_mask, 0] = (100 * intensity[mid1_mask]).astype(np.uint8)
    heatmap[mid1_mask, 1] = (200 * (1 - intensity[mid1_mask])).astype(np.uint8)
    heatmap[mid1_mask, 2] = (50 * intensity[mid1_mask]).astype(np.uint8)

    intensity = (e - 25) / 25
    intensity = np.clip(intensity, 0, 1)
    heatmap[mid2_mask, 0] = (200 * intensity[mid2_mask] + 50).astype(np.uint8)
    heatmap[mid2_mask, 1] = (150 * (1 - intensity[mid2_mask])).astype(np.uint8)
    heatmap[mid2_mask, 2] = 0

    intensity = np.clip((e - 50) / 10, 0, 1)
    heatmap[high_mask, 0] = 255
    heatmap[high_mask, 1] = (100 * (1 - intensity[high_mask])).astype(np.uint8)
    heatmap[high_mask, 2] = 0

    high_regions = blocks.get('high_error_regions', [])
    for region in high_regions:
        r, c = region['row'], region['col']
        y_start, y_end = r * 64, min((r + 1) * 64, height)
        x_start, x_end = c * 64, min((c + 1) * 64, width)

        for y in range(y_start, y_end):
            for x in range(x_start, x_end):
                if y == y_start or y == y_end - 1 or x == x_start or x == x_end - 1:
                    heatmap[y, x] = [255, 0, 0]

    result_img = Image.fromarray(heatmap, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_img.save(output_path, 'PNG')


def analyze_multi_quality_ela(filepath, heatmap_output_path=None):
    result = {
        'quality_levels': [],
        'comparison': {},
        'anomalies': [],
        'verdict': '',
        'confidence': 0,
        'suspicion_level': 'low'
    }

    try:
        img = Image.open(filepath)
    except Exception as e:
        result['verdict'] = f'Cannot open image: {str(e)}'
        return result

    qualities = [95, 90, 85, 75, 60]
    results_by_quality = {}

    for q in qualities:
        ela_result = _perform_ela_analysis(img, q)
        results_by_quality[q] = ela_result
        result['quality_levels'].append({
            'quality': q,
            'mean_error': ela_result.get('mean_error', 0),
            'max_error': ela_result.get('max_error', 0),
            'high_error_percent': ela_result.get('high_error_percent', 0)
        })

    comparison = _compare_quality_levels(results_by_quality)
    result['comparison'] = comparison

    anomalies = _detect_multi_quality_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_ela_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']

    if heatmap_output_path:
        best_ela = results_by_quality.get(90, results_by_quality.get(95))
        blocks = _analyze_ela_blocks(best_ela)
        _generate_ela_heatmap(best_ela, blocks, heatmap_output_path)

    return result


def _compare_quality_levels(results_by_quality):
    comparison = {
        'consistent_pattern': True,
        'irregular_regions': [],
        'most_suspicious_quality': None
    }

    prev_mean = None
    for q in [95, 90, 85, 75, 60]:
        if q not in results_by_quality:
            continue
        current = results_by_quality[q]
        mean_error = current.get('mean_error', 0)

        if prev_mean is not None:
            error_increase = mean_error - prev_mean
            if error_increase > 15:
                comparison['consistent_pattern'] = False

        prev_mean = mean_error

    return comparison


def _detect_multi_quality_anomalies(result):
    anomalies = []

    comparison = result.get('comparison', {})
    if not comparison.get('consistent_pattern', True):
        anomalies.append('Irregular error progression across quality levels - possible selective modification')

    quality_levels = result.get('quality_levels', [])
    if len(quality_levels) >= 2:
        high_error_qualities = [q for q in quality_levels if q.get('high_error_percent', 0) > 3]
        if len(high_error_qualities) >= 3:
            anomalies.append('Multiple quality levels show high error regions')

    return anomalies