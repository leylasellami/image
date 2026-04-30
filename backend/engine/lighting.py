import os
import numpy as np
from PIL import Image


def analyze_lighting(filepath, heatmap_output_path=None):
    result = {
        'lighting_sources': [],
        'direction_analysis': {},
        'consistency': {},
        'shadow_analysis': {},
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

    sources = _detect_lighting_sources(img_array)
    result['lighting_sources'] = sources

    direction = _analyze_light_direction(img_array)
    result['direction_analysis'] = direction

    consistency_data = _check_lighting_consistency(img_array)
    result['consistency'] = consistency_data

    shadows = _analyze_shadows(img_array)
    result['shadow_analysis'] = shadows

    anomalies = _detect_lighting_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_lighting_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']

    if heatmap_output_path:
        _generate_lighting_heatmap(img_array, result, heatmap_output_path)

    return result


def format_lighting_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  LIGHTING ANALYSIS REPORT')
    lines.append('=' * 55)

    sources = result.get('lighting_sources', [])
    if sources:
        lines.append('')
        lines.append('[1. Lighting Sources]')
        for i, src in enumerate(sources):
            lines.append(f'  Source {i+1}:')
            lines.append(f'    Direction        : {src.get("direction", "N/A")}')
            lines.append(f'    Elevation         : {src.get("elevation", "N/A")}')
            lines.append(f'    Intensity         : {src.get("intensity", "N/A")}')
            lines.append(f'    Temperature       : {src.get("temperature", "N/A")}K')

    direction = result.get('direction_analysis', {})
    if direction:
        lines.append('')
        lines.append('[2. Light Direction Analysis]')
        lines.append(f'  Primary Azimuth    : {direction.get("azimuth", "N/A")}')
        lines.append(f'  Primary Elevation   : {direction.get("elevation_angle", "N/A")}')
        lines.append(f'  Consistency Score   : {direction.get("consistency_score", "N/A")}')

    consistency = result.get('consistency', {})
    if consistency:
        lines.append('')
        lines.append('[3. Lighting Consistency]')
        lines.append(f'  Overall Consistency : {consistency.get("overall", "N/A")}')
        lines.append(f'  Region Variance     : {consistency.get("region_variance", "N/A")}')
        lines.append(f'  Inconsistent Regions: {consistency.get("inconsistent_regions", "N/A")}')

    shadows = result.get('shadow_analysis', {})
    if shadows:
        lines.append('')
        lines.append('[4. Shadow Analysis]')
        lines.append(f'  Shadow Detected     : {shadows.get("detected", "N/A")}')
        lines.append(f'  Shadow Direction    : {shadows.get("direction", "N/A")}')
        lines.append(f'  Cast Shadow Ratio   : {shadows.get("cast_ratio", "N/A")}')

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


def _detect_lighting_sources(img_array):
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

    luminance = 0.299 * r + 0.587 * g + 0.114 * b

    height, width = luminance.shape
    gradients_y = np.gradient(luminance, axis=0)
    gradients_x = np.gradient(luminance, axis=1)

    gradient_magnitude = np.sqrt(gradients_y**2 + gradients_x**2)
    gradient_direction = np.arctan2(gradients_y, gradients_x)

    top_h = height // 4
    bottom_h = height - height // 4

    top_avg_intensity = np.mean(luminance[:top_h, :])
    bottom_avg_intensity = np.mean(luminance[bottom_h:, :])
    left_avg = np.mean(luminance[:, :width//4])
    right_avg = np.mean(luminance[:, width-width//4:])

    sources = []

    if top_avg_intensity > bottom_avg_intensity + 20:
        sources.append({
            'direction': 'Top',
            'elevation': 'High',
            'intensity': round(top_avg_intensity, 1),
            'temperature': _estimate_color_temperature(img_array[:top_h, :])
        })

    if bottom_avg_intensity > top_avg_intensity + 20:
        sources.append({
            'direction': 'Bottom',
            'elevation': 'Low',
            'intensity': round(bottom_avg_intensity, 1),
            'temperature': _estimate_color_temperature(img_array[bottom_h:, :])
        })

    if left_avg > right_avg + 20:
        sources.append({
            'direction': 'Left',
            'elevation': 'Medium',
            'intensity': round(left_avg, 1),
            'temperature': _estimate_color_temperature(img_array[:, :width//4])
        })

    if right_avg > left_avg + 20:
        sources.append({
            'direction': 'Right',
            'elevation': 'Medium',
            'intensity': round(right_avg, 1),
            'temperature': _estimate_color_temperature(img_array[:, width-width//4:])
        })

    if not sources:
        center_avg = np.mean(luminance[height//4:height-height//4, width//4:width-width//4])
        sources.append({
            'direction': 'Center/Uniform',
            'elevation': 'Medium',
            'intensity': round(center_avg, 1),
            'temperature': _estimate_color_temperature(img_array)
        })

    return sources


def _estimate_color_temperature(region):
    r = region[:, :, 0]
    g = region[:, :, 1]
    b = region[:, :, 2]

    avg_r = np.mean(r)
    avg_g = np.mean(g)
    avg_b = np.mean(b)

    if avg_r > avg_b * 1.2:
        return 3500
    elif avg_b > avg_r * 1.2:
        return 7000
    else:
        return 5500


def _analyze_light_direction(img_array):
    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    gradients_y = np.gradient(grayscale, axis=0)
    gradients_x = np.gradient(grayscale, axis=1)

    angle_map = np.arctan2(gradients_y, gradients_x)

    angles_deg = np.degrees(angle_map)

    hist, bin_edges = np.histogram(angles_deg.flatten(), bins=36, range=[-180, 180])

    peak_idx = np.argmax(hist)
    dominant_angle = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2

    azimuth = int(dominant_angle) if dominant_angle > 0 else int(dominant_angle + 360)

    if abs(dominant_angle) < 30 or abs(dominant_angle) > 150:
        elevation_angle = 'High'
    elif abs(dominant_angle) > 60 and abs(dominant_angle) < 120:
        elevation_angle = 'Low'
    else:
        elevation_angle = 'Medium'

    variance = np.std(angles_deg)
    consistency_score = round(max(0, 1 - variance / 90) * 100, 1)

    return {
        'azimuth': f'{azimuth}°',
        'elevation_angle': elevation_angle,
        'dominant_angle': round(dominant_angle, 1),
        'consistency_score': consistency_score
    }


def _check_lighting_consistency(img_array):
    height, width = img_array.shape[:2]

    grid_size = 4
    h_block = height // grid_size
    w_block = width // grid_size

    region_intensities = []
    region_luminance = []

    for i in range(grid_size):
        for j in range(grid_size):
            y1, y2 = i * h_block, (i + 1) * h_block
            x1, x2 = j * w_block, (j + 1) * w_block

            region = img_array[y1:y2, x1:x2]
            intensity = np.mean(region)
            region_intensities.append(intensity)
            region_luminance.append((i, j, intensity))

    mean_intensity = np.mean(region_intensities)
    std_intensity = np.std(region_intensities)
    cv = std_intensity / mean_intensity if mean_intensity > 0 else 0

    threshold = mean_intensity * 0.3
    inconsistent = [(i, j, v) for i, j, v in region_luminance if abs(v - mean_intensity) > threshold]

    overall_consistency = round(max(0, 100 - cv * 200), 1)

    return {
        'overall': f'{overall_consistency}%',
        'region_variance': round(cv, 4),
        'inconsistent_regions': len(inconsistent),
        'mean_intensity': round(mean_intensity, 2),
        'std_intensity': round(std_intensity, 2)
    }


def _analyze_shadows(img_array):
    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    median_val = np.median(grayscale)
    dark_threshold = median_val * 0.6

    dark_pixels = grayscale < dark_threshold
    dark_ratio = np.sum(dark_pixels) / (height * width)

    shadow_detected = dark_ratio > 0.05

    if shadow_detected:
        y_coords, x_coords = np.where(dark_pixels)

        if len(x_coords) > 0:
            left_ratio = np.sum(x_coords < width / 2) / len(x_coords)
            top_ratio = np.sum(y_coords < height / 2) / len(y_coords)

            if left_ratio > 0.6:
                shadow_direction = 'Right'
            elif left_ratio < 0.4:
                shadow_direction = 'Left'
            elif top_ratio > 0.6:
                shadow_direction = 'Down'
            elif top_ratio < 0.4:
                shadow_direction = 'Up'
            else:
                shadow_direction = 'Center'
        else:
            shadow_direction = 'Unknown'
    else:
        shadow_direction = 'None'

    return {
        'detected': 'Yes' if shadow_detected else 'No',
        'direction': shadow_direction,
        'cast_ratio': f'{round(dark_ratio * 100, 1)}%' if shadow_detected else 'N/A',
        'dark_pixel_count': int(np.sum(dark_pixels)) if shadow_detected else 0
    }


def _detect_lighting_anomalies(result):
    anomalies = []

    consistency = result.get('consistency', {})
    if consistency.get('inconsistent_regions', 0) > 2:
        anomalies.append(f'{consistency["inconsistent_regions"]} regions have inconsistent lighting - possible splicing')

    direction = result.get('direction_analysis', {})
    if direction.get('consistency_score', 100) < 60:
        anomalies.append(f'Low direction consistency ({direction["consistency_score"]}%) - lighting may come from multiple sources')

    sources = result.get('lighting_sources', [])
    if len(sources) > 2:
        anomalies.append(f'Multiple lighting sources detected ({len(sources)}) - may indicate compositing')

    shadow = result.get('shadow_analysis', {})
    if shadow.get('detected') == 'Yes':
        inconsistent_regions = consistency.get('inconsistent_regions', 0)
        if inconsistent_regions > 0:
            anomalies.append('Shadows present in inconsistent regions - may indicate inserted objects')

    regions = consistency.get('region_variance', 0)
    if regions > 0.15:
        anomalies.append(f'High regional variance ({round(regions, 3)}) - lighting not consistent')

    return anomalies


def _compute_lighting_verdict(result):
    score = 0

    consistency = result.get('consistency', {})
    if consistency.get('inconsistent_regions', 0) > 2:
        score += 40
    elif consistency.get('inconsistent_regions', 0) > 0:
        score += 20

    direction = result.get('direction_analysis', {})
    consistency_score = direction.get('consistency_score', 100)
    if consistency_score < 60:
        score += 30
    elif consistency_score < 80:
        score += 15

    sources = result.get('lighting_sources', [])
    if len(sources) > 2:
        score += 20

    regions = consistency.get('region_variance', 0)
    if regions > 0.15:
        score += 25
    elif regions > 0.1:
        score += 10

    score += len(result.get('anomalies', [])) * 10

    if score >= 50:
        suspicion = 'high'
        verdict = 'Inconsistent Lighting Detected'
        confidence = min(95, score)
    elif score >= 25:
        suspicion = 'medium'
        verdict = 'Suspicious Lighting Patterns'
        confidence = min(85, 60 + score)
    else:
        suspicion = 'low'
        verdict = 'Lighting Consistent'
        confidence = min(90, 100 - score)

    return {
        'verdict': verdict,
        'confidence': confidence,
        'suspicion_level': suspicion
    }


def _generate_lighting_heatmap(img_array, result, output_path):
    from PIL import Image

    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    block_h = height // 4
    block_w = width // 4

    consistency = result.get('consistency', {})
    mean_intensity = consistency.get('mean_intensity', np.mean(grayscale))

    heatmap = np.zeros((height, width, 3), dtype=np.uint8)

    for i in range(4):
        for j in range(4):
            y1, y2 = i * block_h, (i + 1) * block_h
            x1, x2 = j * block_w, (j + 1) * block_w

            region = grayscale[y1:y2, x1:x2]
            avg = np.mean(region)

            deviation = (avg - mean_intensity) / mean_intensity if mean_intensity > 0 else 0

            if deviation > 0.3:
                color = [255, 100, 0]
            elif deviation > 0.15:
                color = [255, 200, 0]
            elif deviation < -0.3:
                color = [50, 50, 255]
            elif deviation < -0.15:
                color = [100, 100, 255]
            else:
                intensity_norm = avg / 255.0
                color = [int(200 * intensity_norm), int(200 * intensity_norm), int(100 * intensity_norm)]

            for y in range(y1, min(y2, height)):
                for x in range(x1, min(x2, width)):
                    heatmap[y, x] = color

    result_img = Image.fromarray(heatmap, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_img.save(output_path, 'PNG')