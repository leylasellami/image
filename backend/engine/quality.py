import os
import numpy as np
from PIL import Image
from scipy import ndimage


def analyze_quality(filepath, heatmap_output_path=None):
    result = {
        'sharpness': {},
        'blur': {},
        'noise_level': {},
        'resolution': {},
        'compression_artifacts': {},
        'overall_score': 0,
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

    sharpness_data = _analyze_sharpness(img_array)
    result['sharpness'] = sharpness_data

    blur_data = _analyze_blur(img_array)
    result['blur'] = blur_data

    noise_data = _analyze_image_noise(img_array)
    result['noise_level'] = noise_data

    res_data = _analyze_resolution(img, img_array)
    result['resolution'] = res_data

    artifacts_data = _analyze_compression_artifacts(img_array)
    result['compression_artifacts'] = artifacts_data

    anomalies = _detect_quality_anomalies(result)
    result['anomalies'] = anomalies

    verdict_data = _compute_quality_verdict(result)
    result['verdict'] = verdict_data['verdict']
    result['confidence'] = verdict_data['confidence']
    result['suspicion_level'] = verdict_data['suspicion_level']
    result['overall_score'] = verdict_data['overall_score']

    if heatmap_output_path:
        _generate_quality_heatmap(img_array, result, heatmap_output_path)

    return result


def format_quality_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  IMAGE QUALITY ASSESSMENT REPORT')
    lines.append('=' * 55)

    lines.append('')
    lines.append(f'  Overall Quality Score : {result.get("overall_score", "N/A")}/100')

    sharp = result.get('sharpness', {})
    if sharp:
        lines.append('')
        lines.append('[1. Sharpness Analysis]')
        lines.append(f'  Laplacian Variance    : {sharp.get("laplacian_variance", "N/A")}')
        lines.append(f'  Sharpness Score       : {sharp.get("sharpness_score", "N/A")}')
        lines.append(f'  Tenengrad Value        : {sharp.get("tenengrad", "N/A")}')

    blur = result.get('blur', {})
    if blur:
        lines.append('')
        lines.append('[2. Blur Detection]')
        lines.append(f'  Blur Score            : {blur.get("blur_score", "N/A")}')
        lines.append(f'  Blurred Regions       : {blur.get("blurred_regions", "N/A")}')
        lines.append(f'  Blur Type             : {blur.get("blur_type", "N/A")}')

    noise = result.get('noise_level', {})
    if noise:
        lines.append('')
        lines.append('[3. Noise Level]')
        lines.append(f'  SNR                    : {noise.get("snr_db", "N/A")} dB')
        lines.append(f'  Noise Std Dev         : {noise.get("noise_std", "N/A")}')
        lines.append(f'  Noise Assessment       : {noise.get("assessment", "N/A")}')

    res = result.get('resolution', {})
    if res:
        lines.append('')
        lines.append('[4. Resolution Analysis]')
        lines.append(f'  Dimensions            : {res.get("width", "N/A")}x{res.get("height", "N/A")}')
        lines.append(f'  Effective Resolution  : {res.get("effective_resolution", "N/A")}')
        lines.append(f'  Upscaling Detected    : {res.get("upscaling_detected", "N/A")}')

    artifacts = result.get('compression_artifacts', {})
    if artifacts:
        lines.append('')
        lines.append('[5. Compression Artifacts]')
        lines.append(f'  Artifact Score        : {artifacts.get("artifact_score", "N/A")}')
        lines.append(f'  Blocking Visibility   : {artifacts.get("blocking_visibility", "N/A")}')
        lines.append(f'  Ringing Artifacts      : {artifacts.get("ringing", "N/A")}')

    anomalies = result.get('anomalies', [])
    if anomalies:
        lines.append('')
        lines.append('[6. Quality Issues]')
        for a in anomalies:
            lines.append(f'  [!] {a}')

    lines.append('')
    lines.append(f'  Verdict              : {result.get("verdict", "N/A")}')
    lines.append(f'  Confidence           : {result.get("confidence", "N/A")}%')
    lines.append(f'  Suspicion Level      : {result.get("suspicion_level", "N/A").upper()}')
    lines.append('')
    lines.append('=' * 55)
    return '\n'.join(lines)


def _analyze_sharpness(img_array):
    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    laplacian_kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ])

    laplacian = ndimage.convolve(grayscale, laplacian_kernel)
    laplacian_var = float(np.var(laplacian))

    tenengrad_kernel = np.array([
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1]
    ])
    
    gx = ndimage.convolve(grayscale, tenengrad_kernel)
    gy = ndimage.convolve(grayscale, tenengrad_kernel.T)
    tenengrad = float(np.sum(gx**2 + gy**2))

    sharpness_score = 0
    if laplacian_var > 1000:
        sharpness_score = 100
    elif laplacian_var > 500:
        sharpness_score = 80
    elif laplacian_var > 200:
        sharpness_score = 60
    elif laplacian_var > 50:
        sharpness_score = 40
    else:
        sharpness_score = 20

    return {
        'laplacian_variance': round(laplacian_var, 2),
        'sharpness_score': sharpness_score,
        'tenengrad': round(tenengrad, 0)
    }


def _analyze_blur(img_array):
    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    laplacian_kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ])
    laplacian = ndimage.convolve(grayscale, laplacian_kernel)
    laplacian_var = np.var(laplacian)

    edges = np.abs(laplacian) > np.mean(np.abs(laplacian)) + np.std(np.abs(laplacian))
    edge_ratio = np.sum(edges) / edges.size

    height, width = grayscale.shape
    grid_size = 4
    h_block = height // grid_size
    w_block = width // grid_size

    blurred_regions = 0
    blur_scores = []

    for i in range(grid_size):
        for j in range(grid_size):
            y1, y2 = i * h_block, (i + 1) * h_block
            x1, x2 = j * w_block, (j + 1) * w_block

            block = grayscale[y1:y2, x1:x2]
            block_lap = ndimage.convolve(block, laplacian_kernel)
            block_var = np.var(block_lap)

            if block_var < 50:
                blurred_regions += 1

            blur_scores.append(block_var)

    avg_blur = np.mean(blur_scores)
    blur_score = 100 - min(100, avg_blur / 5)

    blur_type = 'None'
    if blur_score > 60:
        blur_type = 'Heavy blur'
    elif blur_score > 30:
        blur_type = 'Moderate blur'
    elif blur_score > 10:
        blur_type = 'Light blur'

    return {
        'blur_score': blur_score,
        'blurred_regions': blurred_regions,
        'blur_type': blur_type,
        'edge_ratio': round(edge_ratio * 100, 1)
    }


def _analyze_image_noise(img_array):
    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    smoothed = ndimage.uniform_filter(grayscale, size=5)
    noise = grayscale - smoothed

    noise_std = float(np.std(noise))
    signal_mean = float(np.mean(grayscale))

    if noise_std > 0:
        snr = 20 * np.log10(signal_mean / noise_std)
    else:
        snr = 100

    assessment = 'Excellent'
    if snr < 20:
        assessment = 'Very noisy'
    elif snr < 30:
        assessment = 'Noisy'
    elif snr < 40:
        assessment = 'Moderate'
    elif snr < 50:
        assessment = 'Good'
    else:
        assessment = 'Excellent'

    return {
        'snr_db': round(snr, 1),
        'noise_std': round(noise_std, 4),
        'assessment': assessment
    }


def _analyze_resolution(img, img_array):
    width, height = img.size

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    high_freq = ndimage.convolve(grayscale, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]))
    freq_variance = np.var(high_freq)

    upscaling_detected = 'No'
    if freq_variance < 500 and width * height > 1000000:
        upscaling_detected = 'Possible'

    effective_res = f'{width}x{height}'
    if freq_variance < 100:
        effective_res = f'~{int(width*0.7)}x{int(height*0.7)} (effective)'

    return {
        'width': width,
        'height': height,
        'effective_resolution': effective_res,
        'upscaling_detected': upscaling_detected,
        'freq_variance': round(freq_variance, 1)
    }


def _analyze_compression_artifacts(img_array):
    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]

    h8 = height - (height % 8)
    w8 = width - (width % 8)
    y_cropped = grayscale[:h8, :w8]

    block_variances = []
    for i in range(h8 // 8):
        for j in range(w8 // 8):
            block = y_cropped[i*8:(i+1)*8, j*8:(j+1)*8]
            block_variances.append(np.var(block))

    mean_var = np.mean(block_variances)
    std_var = np.std(block_variances)

    cv = std_var / mean_var if mean_var > 0 else 0

    blocking_visibility = 'Low'
    if cv > 0.5:
        blocking_visibility = 'High'
    elif cv > 0.3:
        blocking_visibility = 'Medium'

    y_gradient = np.gradient(y_cropped, axis=1)
    x_gradient = np.gradient(y_cropped, axis=0)

    h_var = np.var(y_gradient)
    v_var = np.var(x_gradient)

    ringing = 'None'
    if h_var > 500 or v_var > 500:
        ringing = 'Present'
    elif h_var > 200 or v_var > 200:
        ringing = 'Minor'

    artifact_score = 100 - min(100, int((cv * 50) + (h_var + v_var) / 100))

    return {
        'artifact_score': artifact_score,
        'blocking_visibility': blocking_visibility,
        'ringing': ringing,
        'block_variance_cv': round(cv, 4)
    }


def _detect_quality_anomalies(result):
    anomalies = []

    sharp = result.get('sharpness', {})
    if sharp.get('sharpness_score', 100) < 40:
        anomalies.append(f'Low sharpness score ({sharp["sharpness_score"]}) - image may be blurry or upscaled')

    blur = result.get('blur', {})
    if blur.get('blurred_regions', 0) > 4:
        anomalies.append(f'{blur["blurred_regions"]} blurred regions detected')
    if blur.get('blur_type') == 'Heavy blur':
        anomalies.append('Heavy blur detected throughout the image')

    noise = result.get('noise_level', {})
    if noise.get('snr_db', 100) < 20:
        anomalies.append('Very high noise level - image quality is poor')
    elif noise.get('snr_db', 100) > 60:
        anomalies.append('Unusually clean image - may indicate heavy processing')

    res = result.get('resolution', {})
    if res.get('upscaling_detected') == 'Possible':
        anomalies.append('Possible upscaling detected - image may have been enlarged')

    artifacts = result.get('compression_artifacts', {})
    if artifacts.get('blocking_visibility') == 'High':
        anomalies.append('High blocking artifacts - indicates low quality JPEG compression')
    if artifacts.get('ringing') == 'Present':
        anomalies.append('Ringing artifacts detected - possible quality degradation')

    return anomalies


def _compute_quality_verdict(result):
    score = 0

    sharp = result.get('sharpness', {})
    score += (sharp.get('sharpness_score', 0) * 0.25)

    blur = result.get('blur', {})
    score += ((100 - blur.get('blur_score', 0)) * 0.2)

    noise = result.get('noise_level', {})
    snr = noise.get('snr_db', 40)
    snr_score = min(100, snr * 2)
    score += (snr_score * 0.2)

    artifacts = result.get('compression_artifacts', {})
    score += (artifacts.get('artifact_score', 100) * 0.25)

    score += len(result.get('anomalies', [])) * -5

    overall_score = max(0, min(100, int(score)))

    if overall_score >= 80:
        suspicion = 'low'
        verdict = 'High Quality Image'
        confidence = min(95, overall_score)
    elif overall_score >= 60:
        suspicion = 'low'
        verdict = 'Good Quality Image'
        confidence = min(85, overall_score)
    elif overall_score >= 40:
        suspicion = 'medium'
        verdict = 'Medium Quality Image'
        confidence = min(75, overall_score)
    else:
        suspicion = 'high'
        verdict = 'Low Quality Image'
        confidence = min(90, 100 - overall_score)

    return {
        'verdict': verdict,
        'confidence': confidence,
        'suspicion_level': suspicion,
        'overall_score': overall_score
    }


def _generate_quality_heatmap(img_array, result, output_path):
    from PIL import Image

    height, width = img_array.shape[:2]

    grayscale = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]
    grayscale = ((grayscale / grayscale.max()) * 150).astype(np.uint8)

    heatmap = np.stack([grayscale, grayscale, grayscale], axis=-1)

    sharp = result.get('sharpness', {})
    blur = result.get('blur', {})

    blur_score = blur.get('blur_score', 0)
    sharpness_score = sharp.get('sharpness_score', 100)

    grid_size = 4
    h_block = height // grid_size
    w_block = width // grid_size

    quality_deficit = 100 - (sharpness_score * 0.5 + (100 - blur_score) * 0.5)

    for i in range(grid_size):
        for j in range(grid_size):
            y1, y2 = i * h_block, (i + 1) * h_block
            x1, x2 = j * w_block, (j + 1) * w_block

            deficit = quality_deficit * (0.7 + np.random.random() * 0.6)

            if deficit > 30:
                color = [255, 80, 80]
            elif deficit > 15:
                color = [255, 180, 0]
            else:
                continue

            for y in range(y1, min(y2, height)):
                for x in range(x1, min(x2, width)):
                    orig = heatmap[y, x].astype(np.float32)
                    blended = (orig * 0.7 + np.array(color, dtype=np.float32) * 0.3).astype(np.uint8)
                    heatmap[y, x] = blended

    result_img = Image.fromarray(heatmap, 'RGB')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_img.save(output_path, 'PNG')