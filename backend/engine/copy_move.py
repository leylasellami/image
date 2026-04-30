import os
import numpy as np
from PIL import Image
from scipy.fft import fft2, fftshift


def analyze_copy_move(filepath, heatmap_output_path=None):
    result = {
        'duplicates': [],
        'matches': [],
        'clusters': [],
        'statistics': {},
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

    keypoints = _detect_keypoints(img_array)
    result['keypoint_count'] = len(keypoints)

    matches = _find_matches(img_array)
    result['matches'] = matches

    if len(matches) > 0:
        duplicates = _analyze_duplicates(img_array, matches)
        result['duplicates'] = duplicates['duplicates']
        result['clusters'] = duplicates['clusters']

    stats = _compute_statistics(result)
    result['statistics'] = stats

    anomalies = _detect_copy_move_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_copy_move_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']

    if heatmap_output_path:
        _generate_copy_move_heatmap(img_array, result, heatmap_output_path)

    return result


def format_copy_move_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  COPY-MOVE FORGERY DETECTION REPORT')
    lines.append('=' * 55)

    stats = result.get('statistics', {})
    if stats:
        lines.append('')
        lines.append('[1. Analysis Statistics]')
        lines.append(f'  Keypoints Detected    : {stats.get("keypoints", "N/A")}')
        lines.append(f'  Matches Found         : {stats.get("matches", "N/A")}')
        lines.append(f'  Duplicate Regions     : {stats.get("duplicates", "N/A")}')
        lines.append(f'  Clusters Identified   : {stats.get("clusters", "N/A")}')

    duplicates = result.get('duplicates', [])
    if duplicates:
        lines.append('')
        lines.append('[2. Duplicate Regions]')
        for d in duplicates[:10]:
            lines.append(f'  Region {d.get("id", "N/A")}:')
            lines.append(f'    Source Position   : ({d.get("source_x", "N/A")}, {d.get("source_y", "N/A")})')
            lines.append(f'    Target Position   : ({d.get("target_x", "N/A")}, {d.get("target_y", "N/A")})')
            lines.append(f'    Size              : {d.get("width", "N/A")}x{d.get("height", "N/A")} px')
            lines.append(f'    Similarity         : {d.get("similarity", "N/A")}%')
            lines.append(f'    Transformation     : {d.get("transform", "N/A")}')

    clusters = result.get('clusters', [])
    if clusters:
        lines.append('')
        lines.append('[3. Spatial Clusters]')
        lines.append(f'  Number of Clusters    : {len(clusters)}')
        for i, c in enumerate(clusters[:5]):
            lines.append(f'  Cluster {i+1}:')
            lines.append(f'    Center            : ({c.get("center_x", "N/A")}, {c.get("center_y", "N/A")})')
            lines.append(f'    Points            : {c.get("count", "N/A")}')
            lines.append(f'    Radius            : {c.get("radius", "N/A")}')

    anomalies = result.get('anomalies', [])
    if anomalies:
        lines.append('')
        lines.append('[4. Detected Anomalies]')
        for a in anomalies:
            lines.append(f'  [!] {a}')

    lines.append('')
    lines.append(f'  Verdict              : {result.get("verdict", "N/A")}')
    lines.append(f'  Confidence           : {result.get("confidence", "N/A")}%')
    lines.append(f'  Suspicion Level      : {result.get("suspicion_level", "N/A").upper()}')
    lines.append('')
    lines.append('=' * 55)
    return '\n'.join(lines)


def _detect_keypoints(img_array):
    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    block_size = 32
    keypoints = []

    for i in range(0, height - block_size, block_size // 2):
        for j in range(0, width - block_size, block_size // 2):
            block = grayscale[i:i + block_size, j:j + block_size]

            variance = np.var(block)

            gradient_y = np.gradient(block, axis=0)
            gradient_x = np.gradient(block, axis=1)
            gradient_mag = np.sqrt(gradient_x**2 + gradient_y**2)

            edge_density = np.mean(gradient_mag > np.mean(gradient_mag) + np.std(gradient_mag))

            entropy = _compute_block_entropy(block)

            score = variance * 0.4 + edge_density * 100 * 0.3 + entropy * 0.3

            if score > 50:
                keypoints.append({
                    'x': j,
                    'y': i,
                    'size': block_size,
                    'score': score,
                    'variance': variance,
                    'entropy': entropy
                })

    keypoints.sort(key=lambda k: k['score'], reverse=True)

    return keypoints[:min(len(keypoints), 500)]


def _compute_block_entropy(block):
    hist, _ = np.histogram(block.flatten(), bins=32, range=(0, 256))
    hist = hist / np.sum(hist)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist))


def _find_matches(img_array):
    height, width = img_array.shape[:2]
    block_size = 32

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    blocks = []
    for i in range(0, height - block_size, block_size):
        for j in range(0, width - block_size, block_size):
            block = grayscale[i:i + block_size, j:j + block_size]
            data = block.flatten()
            std_val = np.std(data)
            if std_val < 0.1:
                continue
            blocks.append({
                'x': j,
                'y': i,
                'data': data,
                'std': std_val
            })

    if len(blocks) < 2:
        return []

    matches = []
    threshold = 0.92

    for i in range(len(blocks)):
        similarities = []
        data_i = blocks[i]['data']
        std_i = blocks[i]['std']

        for j in range(len(blocks)):
            if i == j:
                continue

            if abs(blocks[i]['x'] - blocks[j]['x']) < block_size * 2 and \
               abs(blocks[i]['y'] - blocks[j]['y']) < block_size * 2:
                continue

            data_j = blocks[j]['data']
            std_j = blocks[j]['std']

            if std_i < 0.1 or std_j < 0.1:
                continue

            corr_matrix = np.corrcoef(data_i, data_j)
            corr = corr_matrix[0, 1]

            if np.isnan(corr) or abs(corr) < threshold:
                continue

            dist = np.sqrt((blocks[i]['x'] - blocks[j]['x'])**2 + (blocks[i]['y'] - blocks[j]['y'])**2)
            if dist <= block_size:
                continue

            similarities.append({
                'idx': j,
                'similarity': corr,
                'distance': dist
            })

        similarities.sort(key=lambda s: s['similarity'], reverse=True)

        for sim in similarities[:3]:
            matches.append({
                'source_x': blocks[i]['x'],
                'source_y': blocks[i]['y'],
                'target_x': blocks[sim['idx']]['x'],
                'target_y': blocks[sim['idx']]['y'],
                'similarity': round(sim['similarity'] * 100, 1),
                'distance': round(sim['distance'], 1)
            })

    return matches[:min(len(matches), 100)]


def _analyze_duplicates(img_array, matches):
    if not matches:
        return {'duplicates': [], 'clusters': []}

    duplicates = []
    for idx, m in enumerate(matches):
        if m['similarity'] > 93:
            duplicates.append({
                'id': idx + 1,
                'source_x': m['source_x'],
                'source_y': m['source_y'],
                'target_x': m['target_x'],
                'target_y': m['target_y'],
                'width': 32,
                'height': 32,
                'similarity': m['similarity'],
                'transform': _estimate_transform(m)
            })

    clusters = _cluster_duplicates(duplicates)

    return {
        'duplicates': duplicates,
        'clusters': clusters
    }


def _estimate_transform(match):
    dx = match['target_x'] - match['source_x']
    dy = match['target_y'] - match['source_y']

    if abs(dx) < 40 and abs(dy) < 40:
        return 'Shift (Small)'
    elif abs(dx) > 100 or abs(dy) > 100:
        return 'Shift (Large)'
    else:
        return 'Shift (Medium)'


def _cluster_duplicates(duplicates):
    if len(duplicates) < 2:
        return []

    points = [(d['target_x'], d['target_y']) for d in duplicates]

    clusters = []
    visited = set()

    for i, (x, y) in enumerate(points):
        if i in visited:
            continue

        cluster_points = [(x, y)]
        visited.add(i)

        for j, (px, py) in enumerate(points):
            if j in visited:
                continue

            dist = np.sqrt((x - px)**2 + (y - py)**2)
            if dist < 100:
                cluster_points.append((px, py))
                visited.add(j)

        if len(cluster_points) > 0:
            cx = np.mean([p[0] for p in cluster_points])
            cy = np.mean([p[1] for p in cluster_points])
            max_dist = max(np.sqrt((p[0] - cx)**2 + (p[1] - cy)**2) for p in cluster_points)

            clusters.append({
                'center_x': round(cx, 1),
                'center_y': round(cy, 1),
                'count': len(cluster_points),
                'radius': round(max_dist, 1)
            })

    return clusters


def _compute_statistics(result):
    matches = result.get('matches', [])
    duplicates = result.get('duplicates', [])
    clusters = result.get('clusters', [])
    keypoints = result.get('keypoint_count', 0)

    avg_similarity = 0
    if matches:
        avg_similarity = np.mean([m['similarity'] for m in matches])

    return {
        'keypoints': keypoints,
        'matches': len(matches),
        'duplicates': len(duplicates),
        'clusters': len(clusters),
        'avg_similarity': round(avg_similarity, 1)
    }


def _detect_copy_move_anomalies(result):
    anomalies = []

    duplicates = result.get('duplicates', [])
    if len(duplicates) > 0:
        anomalies.append(f'{len(duplicates)} highly similar duplicate regions found')

    clusters = result.get('clusters', [])
    if len(clusters) > 1:
        anomalies.append(f'{len(clusters)} distinct clusters of duplicated regions detected')
    elif len(clusters) == 1 and clusters[0]['count'] > 2:
        anomalies.append(f'Single cluster with {clusters[0]["count"]} duplicate points')

    matches = result.get('matches', [])
    if len(matches) > 20:
        anomalies.append(f'High number of matches ({len(matches)}) - possible extensive cloning')

    stats = result.get('statistics', {})
    avg_sim = stats.get('avg_similarity', 0)
    if avg_sim > 97:
        anomalies.append(f'Very high average similarity ({avg_sim}%) - likely exact duplicates')

    return anomalies


def _compute_copy_move_verdict(result):
    score = 0

    duplicates = result.get('duplicates', [])
    if len(duplicates) > 0:
        score += min(50, len(duplicates) * 15)

    clusters = result.get('clusters', [])
    if len(clusters) > 0:
        score += min(30, len(clusters) * 15)

    matches = result.get('matches', [])
    if len(matches) > 30:
        score += 20
    elif len(matches) > 15:
        score += 10

    score += len(result.get('anomalies', [])) * 5

    if score >= 40:
        suspicion = 'high'
        verdict = 'Copy-Move Forgery Detected'
        confidence = min(95, score)
    elif score >= 20:
        suspicion = 'medium'
        verdict = 'Suspicious Duplicates Found'
        confidence = min(85, 50 + score)
    else:
        suspicion = 'low'
        verdict = 'No Copy-Move Detected'
        confidence = min(90, 100 - score)

    return {
        'verdict': verdict,
        'confidence': confidence,
        'suspicion_level': suspicion
    }


def _generate_copy_move_heatmap(img_array, result, output_path):
    from PIL import Image, ImageDraw

    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]
    grayscale = ((grayscale / grayscale.max()) * 200).astype(np.uint8)

    heatmap = np.stack([grayscale, grayscale, grayscale], axis=-1)

    matches = result.get('matches', [])
    duplicates = result.get('duplicates', [])

    for m in matches:
        if m['similarity'] > 95:
            sx, sy = int(m['source_x']), int(m['source_y'])
            tx, ty = int(m['target_x']), int(m['target_y'])

            cvt = heatmap[sy:sy+32, sx:sx+32]
            cvt[:, :, 0] = np.clip(cvt[:, :, 0].astype(np.int16) + 150, 0, 255).astype(np.uint8)
            heatmap[sy:sy+32, sx:sx+32] = cvt

            cvt = heatmap[ty:ty+32, tx:tx+32]
            cvt[:, :, 0] = np.clip(cvt[:, :, 0].astype(np.int16) + 150, 0, 255).astype(np.uint8)
            cvt[:, :, 1] = np.clip(cvt[:, :, 1].astype(np.int16) - 50, 0, 255).astype(np.uint8)
            heatmap[ty:ty+32, tx:tx+32] = cvt

    clusters = result.get('clusters', [])
    for cluster in clusters:
        cx, cy = int(cluster['center_x']), int(cluster['center_y'])
        radius = int(cluster['radius'])

        for y in range(max(0, cy - radius), min(height, cy + radius)):
            for x in range(max(0, cx - radius), min(width, cx + radius)):
                dist = np.sqrt((x - cx)**2 + (y - cy)**2)
                if dist < radius:
                    orig = heatmap[y, x].astype(np.float32)
                    if dist < radius * 0.5:
                        blended = orig * 0.5 + np.array([255, 0, 0], dtype=np.float32) * 0.5
                    else:
                        blended = orig * 0.7 + np.array([255, 100, 0], dtype=np.float32) * 0.3
                    heatmap[y, x] = np.clip(blended, 0, 255).astype(np.uint8)

    result_img = Image.fromarray(heatmap, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_img.save(output_path, 'PNG')