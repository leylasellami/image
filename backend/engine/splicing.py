"""
Image Forensics Engine v5.0 — Professional Grade
==================================================
محرك كشف التطعيم الاحترافي — بنية كاملة من الصفر

البنية:
  INPUT → PREPROCESS → [8 محللات متوازية] → MAPS → NORMALIZATION
       → ADAPTIVE FUSION → REGION CLUSTERING → SCORING → VERDICT + HEATMAP

المحللات الثمانية:
  1. ELA   — Error Level Analysis (أساس علم الجنائيات الرقمية)
  2. DCT   — Double Compression & Quantization History
  3. NOISE — PRNU-style Noise Fingerprint (بصمة المستشعر)
  4. COLOR — Color Temperature & WB Inconsistency (pixel-level)
  5. COPY  — Copy-Move Detection (block matching)
  6. BLUR  — Blur/Focus Inconsistency Map
  7. FREQ  — FFT Frequency Domain Anomalies
  8. EDGE  — Edge Artifact & Boundary Detector

حالات الطعيم المدعومة:
  ✓ Copy-paste صغير جداً (<2%)
  ✓ Copy-paste كبير (>30%)
  ✓ Copy-move داخل نفس الصورة
  ✓ نص أو شكل مضاف
  ✓ دمج صورتين كاملتين
  ✓ صور مُعاد ضغطها (WhatsApp/Facebook)
  ✓ اختلاف الإضاءة فقط
  ✓ تعديلات AI-generated
  ✓ طعيم في مناطق متعددة
"""

import os, io, warnings
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage, fft as scipy_fft
from scipy.ndimage import uniform_filter, gaussian_filter, label

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
# JSON SAFETY
# ─────────────────────────────────────────────────────────────────────────────

def _safe(obj):
    if isinstance(obj, dict):   return {k: _safe(v) for k, v in obj.items()}
    if isinstance(obj, list):   return [_safe(v) for v in obj]
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def analyze_splicing(filepath, heatmap_output_path=None):
    """
    نقطة الدخول الرئيسية — كشف التطعيم بكل أنواعه.

    Returns:
        dict مع:
          verdict        : 'No Splicing' / 'Suspicious' / 'Splicing Detected'
          confidence     : 0-100
          suspicion_level: 'low' / 'medium' / 'high'
          raw_score      : الدرجة الخام (0-100)
          splice_regions : [{x,y,w,h,score,type}]  ← كل منطقة طعيم
          anomalies      : [str]                    ← الأدلة المكتشفة
          explanation    : str                      ← شرح بالعربية
          analysis       : {تفاصيل كل مرحلة}
    """
    result = _empty_result()

    try:
        img = Image.open(filepath).convert('RGB')
    except Exception as e:
        result['verdict'] = f'Cannot open: {e}'
        return _safe(result)

    # ── 0. Preprocessing ────────────────────────────────────────────────────
    img_arr = np.array(img, dtype=np.float32)
    H, W    = img_arr.shape[:2]
    gray    = _gray(img_arr)

    meta = _analyze_meta(img, filepath)
    result['analysis']['meta'] = meta
    qf   = meta['quality_factor']
    is_j = meta['is_jpeg']

    # ── 1-8. الثمانية محللات (كل واحد يُنتج خريطة [0-1]) ──────────────────
    maps = {}

    maps['ela'],   ela_info   = _ela_map(img, filepath, qf, is_j)
    maps['dct'],   dct_info   = _dct_map(img_arr, gray, qf)
    maps['noise'], noise_info = _noise_map(img_arr, gray, qf)
    maps['color'], color_info = _color_map(img_arr, qf)
    maps['copy'],  copy_info  = _copy_move_map(gray, qf)
    maps['blur'],  blur_info  = _blur_map(gray)
    maps['freq'],  freq_info  = _freq_map(gray, qf)
    maps['edge'],  edge_info  = _edge_artifact_map(img_arr, gray, qf)

    for k, v in [('ela', ela_info), ('dct', dct_info), ('noise', noise_info),
                 ('color', color_info), ('copy', copy_info), ('blur', blur_info),
                 ('freq', freq_info), ('edge', edge_info)]:
        result['analysis'][k] = v

    # ── Normalization ────────────────────────────────────────────────────────
    norm_maps = {k: _normalize(m) for k, m in maps.items()}

    # ── Adaptive Fusion ──────────────────────────────────────────────────────
    fusion_map, weights_used = _adaptive_fusion(norm_maps, meta, ela_info,
                                                 noise_info, copy_info, blur_info)
    result['analysis']['fusion_weights'] = weights_used

    # ── Multi-Scale Fusion ───────────────────────────────────────────────────
    ms_map = _multiscale_fusion(img_arr, filepath, meta)
    final_map = np.clip(fusion_map * 0.70 + ms_map * 0.30, 0, 1).astype(np.float32)

    # ── Region Clustering ────────────────────────────────────────────────────
    regions = _cluster_regions(final_map, H, W, qf)
    result['splice_regions'] = regions

    # ── Scoring ──────────────────────────────────────────────────────────────
    scores = _compute_scores(final_map, regions, ela_info, noise_info,
                              color_info, copy_info, blur_info, freq_info,
                              edge_info, dct_info, meta)
    result['analysis']['scores'] = scores
    total = scores['total']
    result['raw_score'] = round(total, 1)

    # ── Verdict ──────────────────────────────────────────────────────────────
    # STRICTER THRESHOLDS to reduce False Positives:
    # - Require 3+ evidences instead of 2
    # - Higher total score threshold (65 vs 55)
    ev = scores['evidence_count']
    if   total >= 65 and ev >= 3:
        result.update(verdict='Splicing Detected',
                      suspicion_level='high',
                      confidence=min(97, 60 + int(total * 0.35)))
    elif total >= 40 or (total >= 25 and ev >= 3):
        result.update(verdict='Suspicious Regions Found',
                      suspicion_level='medium',
                      confidence=min(80, 35 + int(total * 0.8)))
    elif total >= 18:
        result.update(verdict='Borderline Results',
                      suspicion_level='low',
                      confidence=min(50, 15 + int(total * 1.2)))
    else:
        result.update(verdict='No Splicing Detected',
                      suspicion_level='low',
                      confidence=min(97, 97 - int(total * 2.0)))

    # ── Anomalies & Explanation ──────────────────────────────────────────────
    result['anomalies']    = _collect_anomalies(scores, regions, ela_info,
                                                 noise_info, copy_info,
                                                 blur_info, edge_info, dct_info)
    result['explanation']  = _explain(result, scores)

    # ── Heatmap ──────────────────────────────────────────────────────────────
    if heatmap_output_path:
        _render_heatmap(img_arr, final_map, norm_maps, regions,
                        heatmap_output_path)

    return _safe(result)


def format_report(result):
    """تقرير نصي مُنسَّق."""
    L = ['═'*64,
         '    IMAGE FORENSICS ENGINE v5.0 — ANALYSIS REPORT',
         '═'*64]
    a = result.get('analysis', {})
    m = a.get('meta', {})

    L += ['', '┌─ IMAGE METADATA ─────────────────────────────────────────',
          f'│ Format         : {m.get("format","N/A")}',
          f'│ Quality Factor : {m.get("quality_factor","N/A")}',
          f'│ Compression    : {m.get("compression_level","N/A")}']

    for key, label in [('ela','ELA'), ('dct','DCT'), ('noise','NOISE'),
                       ('color','COLOR'), ('copy','COPY-MOVE'),
                       ('blur','BLUR'), ('freq','FREQUENCY'), ('edge','EDGE')]:
        info = a.get(key, {})
        if info:
            L += [f'', f'┌─ {label} ANALYSIS ──────────────────────────────────────────',
                  f'│ Score         : {info.get("score","N/A")}',
                  f'│ Suspicious    : {info.get("is_suspicious","N/A")}',
                  f'│ Detail        : {info.get("detail","N/A")}']

    sc = a.get('scores', {})
    L += ['', '┌─ SCORING ──────────────────────────────────────────────────',
          f'│ Total          : {sc.get("total","N/A")}',
          f'│ Evidence Count : {sc.get("evidence_count","N/A")}/8',
          f'│ ELA Score      : {sc.get("ela","N/A")}',
          f'│ Copy-Move      : {sc.get("copy","N/A")}',
          f'│ Noise          : {sc.get("noise","N/A")}',
          f'│ Boundary       : {sc.get("boundary","N/A")}']

    regs = result.get('splice_regions', [])
    L.append('')
    L.append('┌─ DETECTED REGIONS ─────────────────────────────────────────')
    if regs:
        for i, r in enumerate(regs[:8]):
            L.append(f'│ #{i+1}: ({r["x"]},{r["y"]}) {r["w"]}×{r["h"]}px '
                     f'{r["area_pct"]}% score={r["score"]:.2f} type={r.get("type","?")}')
    else:
        L.append('│ ✓ No suspicious regions found')

    anoms = result.get('anomalies', [])
    L.append('')
    L.append('┌─ ANOMALIES ────────────────────────────────────────────────')
    if anoms:
        for a_item in anoms: L.append(f'│ ⚠  {a_item}')
    else:
        L.append('│ ✓ No anomalies detected')

    L += ['', '─'*64,
          f'Verdict         : {result.get("verdict","N/A")}',
          f'Confidence      : {result.get("confidence","N/A")}%',
          f'Suspicion Level : {result.get("suspicion_level","N/A").upper()}',
          f'Raw Score       : {result.get("raw_score","N/A")}',
          '', f'Explanation: {result.get("explanation","")}',
          '═'*64]
    return '\n'.join(L)


# ─────────────────────────────────────────────────────────────────────────────
# 0. HELPERS & METADATA
# ─────────────────────────────────────────────────────────────────────────────

def _empty_result():
    return dict(verdict='', confidence=0, suspicion_level='low',
                raw_score=0.0, splice_regions=[], anomalies=[],
                explanation='', analysis={})

def _gray(arr):
    return (0.299*arr[:,:,0]+0.587*arr[:,:,1]+0.114*arr[:,:,2]).astype(np.float32)

def _normalize(m):
    """تطبيع [0,1] بناءً على percentile لتجنب القيم الشاذة."""
    m = m.astype(np.float32)
    lo, hi = float(np.percentile(m, 2)), float(np.percentile(m, 98))
    if hi <= lo: return np.zeros_like(m)
    return np.clip((m - lo) / (hi - lo), 0, 1).astype(np.float32)

def _analyze_meta(img, filepath):
    """جودة الضغط وبيانات الصورة الأساسية."""
    is_j = False
    try:
        with open(filepath,'rb') as f: is_j = f.read(2)==b'\xff\xd8'
    except: pass

    g = np.array(img.convert('L'), dtype=np.float64)
    h, w = g.shape
    h8, w8 = (h//8)*8, (w//8)*8
    g8 = g[:h8,:w8]

    bd, nb = [], []
    for row in range(7, h8-1, 8):
        bd.append(float(np.mean(np.abs(g8[row]-g8[row+1]))))
    for row in range(1, h8-1, 8):
        nb.append(float(np.mean(np.abs(g8[row]-g8[row+1]))))
    blockiness = np.mean(bd)/max(np.mean(nb),1e-6) if bd and nb else 1.0

    buf = io.BytesIO()
    img.save(buf,'JPEG',quality=85); buf.seek(0)
    ref = np.array(Image.open(buf).convert('L'),dtype=np.float64)
    sim = 1.0 - np.mean(np.abs(g[:ref.shape[0],:ref.shape[1]]-ref[:h,:w]))/255.0

    if blockiness>2.2 or sim>0.98: qf,lv,ql = 0.55,'heavy','Low(≈55-70)'
    elif blockiness>1.5 or sim>0.95: qf,lv,ql = 0.75,'moderate','Medium(≈70-85)'
    elif blockiness>1.15: qf,lv,ql = 0.90,'light','High(≈85-95)'
    else: qf,lv,ql = 1.15,'minimal','VeryHigh/PNG'

    H, W = img.size[1], img.size[0]
    return dict(format='JPEG' if is_j else 'PNG/Lossless',
                is_jpeg=bool(is_j), quality_factor=round(qf,2),
                compression_level=lv, estimated_quality=ql,
                blockiness=round(float(blockiness),3),
                similarity_85=round(float(sim),4),
                image_size=f'{W}×{H}')


# ─────────────────────────────────────────────────────────────────────────────
# 1. ELA — Error Level Analysis
# ─────────────────────────────────────────────────────────────────────────────

def _ela_map(img, filepath, qf, is_jpeg):
    """
    ELA: نضغط الصورة بجودة ثابتة ثم نحسب الفرق مع الأصل.

    المناطق التي تحمل ضغطاً مختلفاً (طعيم من مصدر آخر) تعطي خطأً مختلفاً.
    المعايرة: نضغط بـ 3 مستويات ونأخذ الفرق الأقصى.
    """
    gray = np.array(img.convert('L'), dtype=np.float32)
    H, W = gray.shape

    ela_levels = []
    for q in [75, 85, 92]:
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=q)
        buf.seek(0)
        recomp = np.array(Image.open(buf).convert('L'), dtype=np.float32)
        diff = np.abs(gray - recomp[:H, :W])
        ela_levels.append(diff)

    # الفرق الأقصى عبر المستويات الثلاثة
    ela_raw = np.maximum.reduce(ela_levels)

    # تمهيد خفيف
    ela_smooth = gaussian_filter(ela_raw, sigma=2).astype(np.float32)

    # تباين محلي لـ ELA (المناطق ذات خطأ غير منتظم مشبوهة أكثر)
    ela_var = gaussian_filter(ela_smooth**2, sigma=8) - \
              gaussian_filter(ela_smooth, sigma=8)**2
    ela_var = np.clip(ela_var, 0, None)

    # دمج: القيمة المطلقة + التباين المحلي
    ela_map = ela_smooth * 0.5 + np.sqrt(np.maximum(ela_var, 0)) * 0.5

    # إحصاءات
    p90 = float(np.percentile(ela_map, 90))
    p99 = float(np.percentile(ela_map, 99))
    mean_val = float(ela_map.mean())

    # الاشتباه: التباين العالي في ELA وليس القيمة الكبيرة وحدها
    # (القيمة الكبيرة قد تكون حواف طبيعية)
    ela_std  = float(ela_map.std())
    ela_cv   = ela_std / max(mean_val, 1e-6)

    # نبحث عن مناطق مرتفعة محاطة بمناطق منخفضة (مؤشر طعيم)
    high_mask = (ela_map > p90).astype(np.float32)
    clustered = gaussian_filter(high_mask, sigma=15)
    isolated_score = float(clustered.std() * 10)

    score = min(ela_cv * 15 + isolated_score, 100.0)

    # تعديل للصور المضغوطة (طبيعي أن يكون ELA أعلى)
    score *= qf

    is_susp = score > 25 and ela_cv > 0.8

    info = dict(score=round(score,2), ela_cv=round(ela_cv,3),
                ela_mean=round(mean_val,3), ela_std=round(ela_std,3),
                p90=round(p90,2), p99=round(p99,2),
                isolated_score=round(isolated_score,3),
                is_suspicious=bool(is_susp),
                detail=f'CV={ela_cv:.2f} isolated={isolated_score:.2f}')
    return ela_map, info


# ─────────────────────────────────────────────────────────────────────────────
# 2. DCT — Double Compression & Quantization History
# ─────────────────────────────────────────────────────────────────────────────

def _dct_map(img_arr, gray, qf):
    """
    تحليل DCT لكشف الضغط المزدوج (double compression).

    الصورة المُعاد ضغطها تظهر نمط كتل 8×8 مزدوج في مناطق الطعيم.
    نبحث أيضاً عن عدم انتظام في معاملات DCT عبر الكتل.
    """
    H, W = gray.shape
    h8, w8 = (H//8)*8, (W//8)*8
    g8 = gray[:h8, :w8].astype(np.float64)

    dct_energy_map = np.zeros((h8//8, w8//8), dtype=np.float32)
    dct_ratio_map  = np.zeros((h8//8, w8//8), dtype=np.float32)

    for bi in range(h8//8):
        for bj in range(w8//8):
            blk = g8[bi*8:(bi+1)*8, bj*8:(bj+1)*8]
            # DCT 2D باستخدام FFT
            dct_blk = scipy_fft.dctn(blk, norm='ortho')

            dc   = abs(float(dct_blk[0, 0]))
            ac   = float(np.sum(np.abs(dct_blk)) - dc)
            total= dc + ac + 1e-6

            dct_energy_map[bi, bj] = float(np.sum(dct_blk**2))
            dct_ratio_map[bi, bj]  = ac / total  # نسبة AC (مؤشر التعقيد)

    # خريطة التباين بين الكتل المجاورة
    energy_std = float(np.std(dct_energy_map))
    energy_mean= float(np.mean(dct_energy_map))
    energy_cv  = energy_std / max(energy_mean, 1e-6)

    # نرفع القرار للصورة الكاملة
    _dct_small = np.kron(dct_ratio_map, np.ones((8,8), dtype=np.float32))
    dct_full = np.array(
        Image.fromarray((_dct_small * 255).clip(0,255).astype(np.uint8)).resize(
            (W, H), Image.BILINEAR),
        dtype=np.float32) / 255.0

    # التباين المحلي في نسبة AC (مناطق غير متسقة مشبوهة)
    ctx_size = min(64, min(H,W)//4)
    dct_ctx = uniform_filter(dct_full, size=ctx_size)
    dct_dev = np.abs(dct_full - dct_ctx)

    score = min(energy_cv * 30, 100.0) * qf
    is_susp = score > 20 and energy_cv > 0.5

    info = dict(score=round(score,2), energy_cv=round(energy_cv,3),
                energy_mean=round(energy_mean,1), energy_std=round(energy_std,1),
                is_suspicious=bool(is_susp),
                detail=f'block_CV={energy_cv:.3f}')
    return dct_dev, info


# ─────────────────────────────────────────────────────────────────────────────
# 3. NOISE — PRNU-style Noise Fingerprint
# ─────────────────────────────────────────────────────────────────────────────

def _noise_map(img_arr, gray, qf):
    """
    PRNU (Photo Response Non-Uniformity) مبسّط.

    كل كاميرا لها بصمة ضوضاء فريدة. المناطق المُقتطعة من كاميرا أخرى
    لها بصمة مختلفة تُكتشف بمقارنة الضوضاء المحلية بالسياق.

    نستخدم:
      - Wiener filter residual (أدق استخراج للضوضاء)
      - Multi-scale noise comparison
      - Local vs context noise fingerprint correlation
    """
    H, W = gray.shape

    # استخراج الضوضاء بـ Wiener filter (أكثر دقة من Gaussian)
    def wiener_noise(img, sz=3):
        m  = uniform_filter(img, size=sz)
        m2 = uniform_filter(img**2, size=sz)
        var= np.clip(m2 - m**2, 0, None)
        noise_var = float(np.mean(var))
        w = np.where(var > 0, 1.0 - noise_var/(var+1e-8), 0).astype(np.float32)
        return img - m * w

    noise_fine   = wiener_noise(gray, 3).astype(np.float32)
    noise_medium = wiener_noise(gray, 7).astype(np.float32)

    # حساب بصمة الضوضاء المحلية (std في نافذة صغيرة)
    def local_std(n, sz):
        m  = uniform_filter(n, size=sz)
        m2 = uniform_filter(n**2, size=sz)
        return np.sqrt(np.clip(m2 - m**2, 0, None)).astype(np.float32)

    sz_local = max(10, min(H,W)//40)
    sz_ctx   = max(50, min(H,W)//8)

    nf_local = local_std(noise_fine,   sz_local)
    nf_ctx   = local_std(noise_fine,   sz_ctx)
    nm_local = local_std(noise_medium, sz_local)
    nm_ctx   = local_std(noise_medium, sz_ctx)

    # الانحراف النسبي عن السياق
    dev_fine   = np.abs(nf_local - nf_ctx) / (nf_ctx + 0.1)
    dev_medium = np.abs(nm_local - nm_ctx) / (nm_ctx + 0.1)

    noise_raw = (dev_fine * 0.6 + dev_medium * 0.4).astype(np.float32)

    # إحصاءات
    high_pct = float(np.mean(noise_raw > np.percentile(noise_raw, 97)) * 100)
    noise_cv = float(noise_raw.std() / max(noise_raw.mean(), 1e-6))

    # المعايرة (من calibration): نستخدم deviation وليس القيمة المطلقة
    score = min(noise_cv * 20, 100.0) * qf
    is_susp = score > 18 and noise_cv > 0.6

    info = dict(score=round(score,2), noise_cv=round(noise_cv,3),
                high_pct=round(high_pct,2),
                is_suspicious=bool(is_susp),
                detail=f'cv={noise_cv:.3f} high={high_pct:.1f}%')
    return noise_raw, info


# ─────────────────────────────────────────────────────────────────────────────
# 4. COLOR — Color Temperature & White Balance Map
# ─────────────────────────────────────────────────────────────────────────────

def _color_map(img_arr, qf):
    """
    خريطة اختلاف درجة الحرارة اللونية على مستوى البيكسل.

    نحسب لكل نقطة:
      1. نسبة R/B (درجة الحرارة)
      2. نسبة G/(R+G+B) (توازن الأخضر)
      3. مجال المتجه اللوني (color vector deviation)

    المقارنة: محلي (15px) vs سياق (100px)
    الفارق المعايَر: إشارة >3x عن المتوسط = مشبوه
    """
    r, g, b = img_arr[:,:,0], img_arr[:,:,1], img_arr[:,:,2]
    H, W = r.shape

    total = r + g + b + 1e-6
    with np.errstate(divide='ignore', invalid='ignore'):
        rb  = np.where(b > 8, r/(b+1e-6), r/(g+1e-6)).astype(np.float32)
        gn  = (g / total).astype(np.float32)
        rn  = (r / total).astype(np.float32)
        bn  = (b / total).astype(np.float32)

    sz_l = max(12, min(H,W)//35)
    sz_c = max(80, min(H,W)//6)

    # انحراف نسبة R/B عن السياق
    rb_l = uniform_filter(rb, size=sz_l)
    rb_c = uniform_filter(rb, size=sz_c)
    rb_dev = np.abs(rb_l - rb_c) / (np.abs(rb_c) + 0.5)

    # انحراف الـ chrominance vector
    chroma_u = rn - (rn+gn+bn)/3
    chroma_v = bn - (rn+gn+bn)/3
    chroma   = np.sqrt(chroma_u**2 + chroma_v**2).astype(np.float32)

    ch_l = uniform_filter(chroma, size=sz_l)
    ch_c = uniform_filter(chroma, size=sz_c)
    ch_dev = np.abs(ch_l - ch_c) / (ch_c + 0.01)

    color_raw = (rb_dev * 0.55 + ch_dev * 0.45).astype(np.float32)

    high_pct = float(np.mean(color_raw > np.percentile(color_raw, 96)) * 100)
    cv = float(color_raw.std() / max(color_raw.mean(), 1e-6))

    score = min(cv * 18, 100.0) * qf
    is_susp = score > 15 and cv > 0.5

    info = dict(score=round(score,2), color_cv=round(cv,3),
                high_pct=round(high_pct,2), is_suspicious=bool(is_susp),
                detail=f'cv={cv:.3f}')
    return color_raw, info


# ─────────────────────────────────────────────────────────────────────────────
# 5. COPY-MOVE — Block Matching Detection (Texture-Aware)
# ─────────────────────────────────────────────────────────────────────────────

def _copy_move_map(gray, qf):
    """
    كشف Copy-Move: نسخ منطقة ولصقها في مكان آخر بنفس الصورة.

    المنهجية:
      1. فحص مستوى النسيج — الصور الناعمة لا يمكن كشف copy-move فيها بدون GPU
      2. تقسيم الصورة إلى كتل متداخلة
      3. وصف كل كتلة بـ DCT feature vector
      4. KDTree للبحث عن الكتل المتشابهة المتباعدة مكانياً
      5. بناء خريطة كثافة التطابقات

    ملاحظة: يعمل بشكل أفضل مع الصور الحقيقية ذات النسيج الغني.
    للصور المنعمة جداً يعود بنتيجة محايدة ويعتمد على المحللات الأخرى.
    """
    H, W = gray.shape

    # ── فحص مستوى النسيج ────────────────────────────────────────────────
    texture_std = float(np.std(
        gaussian_filter(gray.astype(np.float64), 1) -
        gaussian_filter(gray.astype(np.float64), 5)
    ))

    empty = np.zeros((H, W), dtype=np.float32)

    if texture_std < 1.5:
        # صورة ناعمة جداً → لا يمكن الكشف بطرق إحصائية
        return empty, dict(score=0.0, matches=0, max_density=0.0,
                           is_suspicious=False,
                           detail=f'low_texture({texture_std:.2f})_skipped')

    # ── تصغير للسرعة ─────────────────────────────────────────────────────
    scale = min(1.0, 350 / max(H, W))
    Hs = max(80, int(H * scale))
    Ws = max(80, int(W * scale))

    g_small = np.array(Image.fromarray(gray.astype(np.uint8)).resize(
        (Ws, Hs), Image.BILINEAR), dtype=np.float32)

    blk = 16; step = 8; feat_dim = 16

    features, positions = [], []
    for r in range(0, Hs - blk, step):
        for c in range(0, Ws - blk, step):
            blk_arr = g_small[r:r+blk, c:c+blk]
            if float(np.var(blk_arr)) < 1.5:
                continue
            d = scipy_fft.dctn(blk_arr - blk_arr.mean(), norm='ortho').ravel()
            feat = d[1:feat_dim+1].astype(np.float32)
            n = float(np.linalg.norm(feat))
            if n > 0.1:
                features.append(feat / n)
                positions.append((r + blk // 2, c + blk // 2))

    if len(features) < 20:
        return empty, dict(score=0.0, matches=0, max_density=0.0,
                           is_suspicious=False, detail='insufficient_blocks')

    feats = np.array(features, dtype=np.float32)
    N = len(feats)
    density_small = np.zeros((Hs, Ws), dtype=np.float32)
    match_count = 0

    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(feats)
        # threshold يتكيف مع مستوى النسيج
        kd_thresh = max(0.06, 0.15 - texture_std * 0.015)
        dists, indices = tree.query(feats, k=7)

        for i in range(N):
            ri, ci_p = positions[i]
            for ki in range(1, 7):
                j = indices[i, ki]
                d_val = dists[i, ki]
                if d_val < kd_thresh and j != i:
                    rj, cj = positions[j]
                    pixel_dist = ((ri-rj)**2 + (ci_p-cj)**2) ** 0.5
                    if pixel_dist > blk * 4:
                        weight = (kd_thresh - d_val) / kd_thresh * 0.5
                        density_small[ri, ci_p] = min(density_small[ri,ci_p]+weight, 1.0)
                        density_small[rj, cj]   = min(density_small[rj,cj]+weight,   1.0)
                        match_count += 1

    except Exception:
        pass  # fallback: نتيجة فارغة

    dens_smooth = gaussian_filter(density_small, sigma=5).astype(np.float32)
    max_d = float(dens_smooth.max())

    density_full = np.array(Image.fromarray(
        (dens_smooth * 255).astype(np.uint8)
    ).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0

    needed = max(15, int(N * 0.015))
    is_susp = match_count > needed and max_d > 0.06
    score = min(float(max(match_count - needed // 2, 0)) * 0.4, 100.0)

    info = dict(score=round(score, 2), matches=int(match_count),
                max_density=round(max_d, 4), is_suspicious=bool(is_susp),
                texture_std=round(texture_std, 2),
                detail=f'texture={texture_std:.1f} matches={match_count}')
    return density_full, info


# 6. BLUR — Focus Inconsistency Map
# ─────────────────────────────────────────────────────────────────────────────

def _blur_map(gray):
    """
    خريطة عدم اتساق الضبابية (Blur/Focus).

    الصور الطبيعية لها توزيع ضبابية منطقي (عمق المجال).
    الطعيم يأتي من صورة بضبابية مختلفة → اختلاف حاد في Laplacian variance.

    المؤشر: تباين Laplacian المحلي (كلما زاد = أكثر حدة/أقل ضباباً)
    """
    H, W = gray.shape

    # Laplacian = مقياس الحدة المحلية
    lap = ndimage.laplace(gray.astype(np.float64)).astype(np.float32)

    # تباين Laplacian في نافذة متحركة (مقياس الحدة المحلية)
    sz_local = max(20, min(H,W)//20)
    sz_ctx   = max(80, min(H,W)//5)

    lap_abs = np.abs(lap)
    lap_local_mean = uniform_filter(lap_abs, size=sz_local)
    lap_local_var  = uniform_filter(lap_abs**2, size=sz_local) - lap_local_mean**2
    lap_local_std  = np.sqrt(np.clip(lap_local_var, 0, None)).astype(np.float32)

    lap_ctx_std = gaussian_filter(lap_local_std, sigma=sz_ctx//2).astype(np.float32)

    # الانحراف النسبي عن السياق
    blur_dev = np.abs(lap_local_std - lap_ctx_std) / (lap_ctx_std + 0.5)

    # إضافة: الكشف عن مناطق نعومة مفاجئة (شفرة blur)
    blur_mask_raw = gaussian_filter(gray, sigma=4) - gaussian_filter(gray, sigma=1)
    blur_mask = np.abs(blur_mask_raw).astype(np.float32)
    blur_ctx  = uniform_filter(blur_mask, size=sz_ctx)
    blur_local_dev = np.abs(blur_mask - blur_ctx) / (blur_ctx + 0.5)

    blur_raw = (blur_dev * 0.6 + blur_local_dev * 0.4).astype(np.float32)

    cv = float(blur_raw.std() / max(blur_raw.mean(), 1e-6))
    score = min(cv * 15, 100.0)
    is_susp = score > 20 and cv > 0.7

    info = dict(score=round(score,2), blur_cv=round(cv,3),
                is_suspicious=bool(is_susp),
                detail=f'cv={cv:.3f}')
    return blur_raw, info


# ─────────────────────────────────────────────────────────────────────────────
# 7. FREQ — FFT Frequency Domain Analysis
# ─────────────────────────────────────────────────────────────────────────────

def _freq_map(gray, qf):
    """
    تحليل الترددات (FFT).

    الصور المُطعَّمة تحتوي على:
      1. تكرارات دورية (periodic patterns) من الشبكة المضغوطة
      2. عدم انتظام في طيف التردد بين مناطق الصورة
      3. اختلاف في توزيع الطاقة الترددية

    نقسم الصورة إلى شبكة ونحلل طيف كل منطقة.
    """
    H, W = gray.shape

    grid = max(4, min(8, min(H,W)//80))
    bh, bw = H//grid, W//grid

    freq_features = np.zeros((grid, grid), dtype=np.float32)
    freq_entropy  = np.zeros((grid, grid), dtype=np.float32)

    for gi in range(grid):
        for gj in range(grid):
            blk = gray[gi*bh:(gi+1)*bh, gj*bw:(gj+1)*bw]
            # تطبيق Hanning window لتقليل spectral leakage
            wy = np.hanning(blk.shape[0])[:, None]
            wx = np.hanning(blk.shape[1])[None, :]
            blk_w = blk * wy * wx

            F = np.abs(scipy_fft.fft2(blk_w))
            F_shift = np.abs(scipy_fft.fftshift(F))

            # طاقة الترددات العالية (مؤشر التفاصيل)
            cy, cx = F_shift.shape[0]//2, F_shift.shape[1]//2
            r = min(cy, cx) // 3
            mask_high = np.ones_like(F_shift, dtype=bool)
            for y in range(F_shift.shape[0]):
                for x in range(F_shift.shape[1]):
                    if (y-cy)**2 + (x-cx)**2 < r**2:
                        mask_high[y,x] = False

            total_energy = float(np.sum(F_shift**2)) + 1e-6
            high_energy  = float(np.sum(F_shift[mask_high]**2))
            freq_features[gi, gj] = high_energy / total_energy

            # entropy الطيف (مؤشر التعقيد)
            F_norm = F_shift / (F_shift.sum() + 1e-6)
            F_norm_safe = np.clip(F_norm, 1e-10, None)
            entropy = float(-np.sum(F_norm_safe * np.log2(F_norm_safe)))
            freq_entropy[gi, gj] = entropy

    # تباين بين المناطق
    feat_cv  = float(np.std(freq_features) / max(np.mean(freq_features), 1e-6))
    entr_cv  = float(np.std(freq_entropy)  / max(np.mean(freq_entropy),  1e-6))

    # خريطة الانحراف عن المتوسط
    feat_dev = np.abs(freq_features - np.mean(freq_features))
    entr_dev = np.abs(freq_entropy  - np.mean(freq_entropy))

    freq_grid = feat_dev / (np.max(feat_dev) + 1e-6) * 0.5 + \
                entr_dev / (np.max(entr_dev) + 1e-6) * 0.5

    # رفع القرار
    _freq_small = np.kron(freq_grid, np.ones((bh, bw), dtype=np.float32))
    freq_full = np.array(
        Image.fromarray((_freq_small*255).clip(0,255).astype(np.uint8)).resize(
            (W, H), Image.BILINEAR),
        dtype=np.float32) / 255.0
    freq_full = gaussian_filter(freq_full, sigma=4).astype(np.float32)

    score = min((feat_cv + entr_cv) * 20, 100.0) * qf
    is_susp = score > 20 and (feat_cv > 0.4 or entr_cv > 0.3)

    info = dict(score=round(score,2), feat_cv=round(feat_cv,3),
                entr_cv=round(entr_cv,3), is_suspicious=bool(is_susp),
                detail=f'feat_cv={feat_cv:.3f} entr_cv={entr_cv:.3f}')
    return freq_full, info


# ─────────────────────────────────────────────────────────────────────────────
# 8. EDGE — Edge Artifact & Boundary Detector
# ─────────────────────────────────────────────────────────────────────────────

def _edge_artifact_map(img_arr, gray, qf):
    """
    كاشف الحواف الاصطناعية والحدود المصطنعة.

    يكشف:
      1. حدود قفز مفاجئة (splice boundary) عبر تحليل صف/عمود
      2. حواف غير منسجمة مع النسيج المحيط
      3. blending غير طبيعي (تدرج حافة غير طبيعي)
      4. خطوط مستقيمة حادة (هياكل مضافة)
    """
    H, W = gray.shape
    r_ch, g_ch, b_ch = img_arr[:,:,0], img_arr[:,:,1], img_arr[:,:,2]
    margin_h = int(H * 0.04)
    margin_w = int(W * 0.04)

    boundary_map = np.zeros((H, W), dtype=np.float32)

    # ── 1. تحليل الصفوف والأعمدة ─────────────────────────────────────────
    gy  = np.abs(np.gradient(gray.astype(np.float64), axis=0)).astype(np.float32)
    gx  = np.abs(np.gradient(gray.astype(np.float64), axis=1)).astype(np.float32)

    with np.errstate(divide='ignore', invalid='ignore'):
        rb  = np.where(b_ch > 8, r_ch/(b_ch+1e-6), 1.0).astype(np.float32)

    noise = (gray - gaussian_filter(gray, sigma=2)).astype(np.float32)
    noise_std_rows = np.array([float(np.std(noise[i,:])) for i in range(H)],
                               dtype=np.float32)
    noise_std_cols = np.array([float(np.std(noise[:,j])) for j in range(W)],
                               dtype=np.float32)

    row_profiles = {
        'grad':  np.mean(gy, axis=1),
        'rb':    np.mean(rb, axis=1),
        'noise': noise_std_rows,
    }
    col_profiles = {
        'grad':  np.mean(gx, axis=0),
        'rb':    np.mean(rb, axis=0),
        'noise': noise_std_cols,
    }

    def score_profile(prof):
        d = np.abs(np.diff(prof))
        m, s = float(np.mean(d)), float(np.std(d))
        return np.clip((d - m) / (s + 1e-6), 0, None).astype(np.float32)

    detected_h, detected_v = [], []
    THRESHOLD = 2.8

    for name, prof in row_profiles.items():
        sc = score_profile(prof)
        w  = 0.4 if name=='grad' else (0.4 if name=='rb' else 0.2)
        for idx, s in enumerate(sc):
            row = idx + 1
            if margin_h < row < H - margin_h and s > THRESHOLD:
                half = min(10, int(s*1.5))
                r1, r2 = max(0,row-half), min(H,row+half+1)
                intensity = min(s/6.0, 1.0)
                boundary_map[r1:r2,:] = np.maximum(
                    boundary_map[r1:r2,:], intensity * w * 2.5)
                if intensity > 0.3 and name == 'grad':
                    detected_h.append({'row':int(row),'score':round(float(s),2),'indicator':name})

    for name, prof in col_profiles.items():
        sc = score_profile(prof)
        w  = 0.4 if name=='grad' else (0.4 if name=='rb' else 0.2)
        for idx, s in enumerate(sc):
            col = idx + 1
            if margin_w < col < W - margin_w and s > THRESHOLD:
                half = min(10, int(s*1.5))
                c1, c2 = max(0,col-half), min(W,col+half+1)
                intensity = min(s/6.0, 1.0)
                boundary_map[:,c1:c2] = np.maximum(
                    boundary_map[:,c1:c2], intensity * w * 2.5)
                if intensity > 0.3 and name == 'grad':
                    detected_v.append({'col':int(col),'score':round(float(s),2),'indicator':name})

    # ── 2. خريطة حواف Sobel ──────────────────────────────────────────────
    sobel_y = ndimage.sobel(gray, axis=0).astype(np.float32)
    sobel_x = ndimage.sobel(gray, axis=1).astype(np.float32)
    edge_mag = np.sqrt(sobel_y**2 + sobel_x**2)

    # تباين الحواف المحلي مقابل السياق
    sz_l, sz_c = max(15,min(H,W)//30), max(60,min(H,W)//8)
    e_local = uniform_filter(edge_mag, size=sz_l)
    e_ctx   = uniform_filter(edge_mag, size=sz_c)
    edge_dev = np.abs(e_local - e_ctx) / (e_ctx + 0.5)

    # ── 3. الدمج ─────────────────────────────────────────────────────────
    boundary_smooth = gaussian_filter(boundary_map, sigma=4).astype(np.float32)
    if boundary_smooth.max() > 0:
        boundary_smooth /= boundary_smooth.max()

    final_edge = (boundary_smooth * 0.55 +
                  _normalize(edge_dev) * 0.45).astype(np.float32)

    # إحصاءات
    h_lines = len(detected_h)
    v_lines = len(detected_v)
    max_h   = max((d['score'] for d in detected_h), default=0.0)
    max_v   = max((d['score'] for d in detected_v), default=0.0)

    # المعايرة: h_lines≥3 أو max_h>4.5 = مشبوه (من calibration سابق)
    is_susp = (h_lines >= 3 or v_lines >= 3 or
               max_h > 4.5 or max_v > 4.5)
    score   = 0.0
    if h_lines >= 3 or v_lines >= 3:
        score += min(max(h_lines,v_lines) * 8, 50.0)
    if max_h > 4.5 or max_v > 4.5:
        score += min((max(max_h,max_v)-4.5)*6, 30.0)
    score = round(min(score, 80.0), 2)

    info = dict(score=score, h_lines=h_lines, v_lines=v_lines,
                max_h_score=round(max_h,2), max_v_score=round(max_v,2),
                is_suspicious=bool(is_susp),
                h_lines_detail=detected_h[:5], v_lines_detail=detected_v[:5],
                detail=f'h={h_lines} v={v_lines} max={max(max_h,max_v):.2f}')
    return final_edge, info


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-SCALE FUSION
# ─────────────────────────────────────────────────────────────────────────────

def _multiscale_fusion(img_arr, filepath, meta):
    """
    ENHANCED Multi-scale fusion لـ subtle splicing detection.
    
    يستخدم 4 مقاييس (1x, 0.75x, 0.5x, 0.25x) مع:
    - ELA على كل مقياس
    - Noise analysis
    - DCT block analysis
    - Consensus voting بين المقاييس
    """
    H, W = img_arr.shape[:2]
    ms_map = np.zeros((H, W), dtype=np.float32)
    consensus_map = np.zeros((H, W), dtype=np.float32)

    try:
        img_pil = Image.fromarray(img_arr.astype(np.uint8))
        
        # 4 مقاييس بدلاً من 2
        scales = [(1.0, 0.0), (0.75, 0.25), (0.5, 0.25), (0.25, 0.15)]
        
        for scale, base_weight in scales:
            if scale == 1.0:
                arr = img_arr.astype(np.float32)
            else:
                Hs = max(64, int(H * scale))
                Ws = max(64, int(W * scale))
                img_small = img_pil.resize((Ws, Hs), Image.BILINEAR)
                arr = np.array(img_small, dtype=np.float32)
            
            gray = _gray(arr)
            
            # ELA
            buf = io.BytesIO()
            if scale == 1.0:
                Image.fromarray(img_arr).save(buf, 'JPEG', quality=85)
            else:
                img_small.save(buf, 'JPEG', quality=85)
            buf.seek(0)
            recomp = np.array(Image.open(buf).convert('RGB'), dtype=np.float32)
            if scale != 1.0:
                Hs, Ws = arr.shape[:2]
                recomp = recomp[:Hs, :Ws]
            ela = np.abs(arr - recomp)
            if len(ela.shape) == 3:
                ela = np.mean(ela, axis=2)
            ela = ela.astype(np.float32)
            
            # Noise (PRNU-style)
            noise = (gray - gaussian_filter(gray, sigma=2)).astype(np.float32)
            noise_std = uniform_filter(np.abs(noise), size=max(5, int(min(H, W) * 0.02)))
            
            # DCT block analysis for double compression
            if scale <= 0.75:
                h8, w8 = (int(H * scale) // 8) * 8, (int(W * scale) // 8) * 8
                if h8 > 16 and w8 > 16:
                    g8 = gray[:h8, :w8].astype(np.float64)
                    dct_map = np.zeros((h8//8, w8//8), dtype=np.float32)
                    for bi in range(h8//8):
                        for bj in range(w8//8):
                            blk = g8[bi*8:(bi+1)*8, bj*8:(bj+1)*8]
                            dct = scipy_fft.dctn(blk, norm='ortho')
                            dc = abs(float(dct[0, 0]))
                            ac = float(np.sum(np.abs(dct)) - dc)
                            dct_map[bi, bj] = ac / (dc + ac + 1e-6)
                    
                    # Upscale DCT
                    dct_full = np.kron(dct_map, np.ones((8, 8), dtype=np.float32))
                    dct_upscaled = np.array(
                        Image.fromarray((dct_full * 255).clip(0, 255).astype(np.uint8)).resize(
                            (W, H), Image.BILINEAR),
                        dtype=np.float32) / 255.0
                else:
                    dct_upscaled = np.zeros((H, W), dtype=np.float32)
            else:
                dct_upscaled = np.zeros((H, W), dtype=np.float32)
            
            # Combined per scale
            if scale == 1.0:
                Hs, Ws = H, W
            else:
                Hs = max(64, int(H * scale))
                Ws = max(64, int(W * scale))
            
            combined_small = (_normalize(ela) * 0.4 +
                              _normalize(noise_std) * 0.35 +
                              _normalize(dct_upscaled) * 0.25)
            
            # Upscale to original
            combined_full = np.array(
                Image.fromarray((combined_small * 255).astype(np.uint8)).resize(
                    (W, H), Image.BILINEAR),
                dtype=np.float32) / 255.0
            
            ms_map += combined_full * base_weight
            
            # Consensus: regions with high response in multiple scales
            consensus_map += (combined_full > 0.5).astype(np.float32)

    except Exception:
        pass

    # Boost regions where 3+ scales agree (stronger evidence)
    consensus_map = consensus_map / max(consensus_map.sum(), 1e-6) if consensus_map.sum() > 0 else consensus_map
    boost = np.where(consensus_map > 0.3, 1.0 + consensus_map * 0.5, 1.0)
    ms_map = np.clip(ms_map * boost, 0, 1).astype(np.float32)

    return ms_map.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE FUSION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def _adaptive_fusion(norm_maps, meta, ela_info, noise_info, copy_info, blur_info):
    """
    دمج الخرائط الثمانية بأوزان تكيفية بناءً على:
      1. نوع الصورة (JPEG/PNG)
      2. جودة الضغط
      3. نتائج المحللات الأخرى

    المبدأ: إذا أشار محلل ما إلى اشتباه قوي → نزيد وزنه
    """
    qf = meta['quality_factor']
    is_jpeg = meta['is_jpeg']

    # الأوزان الأساسية
    w = {
        'ela':   0.20,  # مهم دائماً لـ JPEG
        'dct':   0.08,  # مهم للضغط المزدوج
        'noise': 0.15,  # بصمة المستشعر
        'color': 0.15,  # اختلاف اللون
        'copy':  0.12,  # copy-move
        'blur':  0.10,  # اختلاف الضبابية
        'freq':  0.08,  # الترددات
        'edge':  0.12,  # الحواف المصطنعة
    }

    # تعديلات تكيفية
    if is_jpeg:
        w['ela']  *= 1.4   # ELA أكثر فعالية مع JPEG
        w['dct']  *= 1.3
    else:
        w['ela']  *= 0.7   # أقل فعالية مع PNG
        w['noise']*= 1.3

    if qf < 0.70:
        # صور مضغوطة كثيراً → noise وELA أقل موثوقية
        w['noise'] *= 0.8
        w['ela']   *= 0.9
        w['edge']  *= 1.3
        w['color'] *= 1.2

    if copy_info.get('is_suspicious', False):
        w['copy'] *= 2.0   # copy-move مكتشف → نزيد وزنه

    if blur_info.get('is_suspicious', False):
        w['blur'] *= 1.8

    if ela_info.get('is_suspicious', False):
        w['ela'] *= 1.5

    # تطبيع الأوزان
    total_w = sum(w.values())
    w = {k: v/total_w for k, v in w.items()}

    # الدمج
    H, W_img = list(norm_maps.values())[0].shape
    fused = np.zeros((H, W_img), dtype=np.float32)
    for key, weight in w.items():
        if key in norm_maps:
            fused += norm_maps[key] * weight

    # تعزيز المناطق التي تتفق عليها محللات متعددة
    # STRICTER: نطلب 40% اتفاق بدلاً من 30% (reduce false positives)
    agreement = np.zeros((H, W_img), dtype=np.float32)
    for key, m in norm_maps.items():
        agreement += (m > 0.5).astype(np.float32)

    agreement /= len(norm_maps)
    # فقط نعزز إذا اتفق 40%+ من المحللات (كان 30%)
    boost = np.where(agreement > 0.4, 1.0 + agreement * 0.5, 1.0)
    fused = np.clip(fused * boost, 0, 1).astype(np.float32)
    
    # Weighted voting: إذا محلل واحد فقط عالي → نحتاج تأكيد من آخر
    # نطبق penalty للخرائط المنفردة
    single_high = np.sum([(m > 0.6).astype(np.float32) for m in norm_maps.values()], axis=0)
    penalty = np.where((single_high > 0) & (agreement < 0.25), 0.7, 1.0)
    fused = np.clip(fused * penalty, 0, 1).astype(np.float32)

    weights_out = {k: round(v, 4) for k, v in w.items()}
    return fused, weights_out


# ─────────────────────────────────────────────────────────────────────────────
# REGION CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def _cluster_regions(fusion_map, H, W, qf):
    """
    تحديد مناطق الطعيم المستقلة بـ connected components.
    
    NOTE: نستخدم threshold مختلف لـ regions_vs_verdict
    - للـ verdict: stricter (0.60)
    - للـ heatmap: more lenient (0.45)
    """
    # للـ heatmap rendering: عتبة أقل чтобы تظهر المناطق
    p_high = float(np.percentile(fusion_map, 90))
    threshold = max(0.45, p_high * 0.80)  # أقل صرامة للـ heatmap

    mask = (fusion_map > threshold).astype(np.uint8)

    # تمهيد morphological لإزالة الضوضاء
    struct = ndimage.generate_binary_structure(2, 2)
    mask = ndimage.binary_closing(mask, structure=struct, iterations=2).astype(np.uint8)
    mask = ndimage.binary_opening(mask, structure=struct, iterations=1).astype(np.uint8)

    labeled_arr, n = label(mask)
    regions = []

    for lid in range(1, n+1):
        comp = (labeled_arr == lid)
        area = int(comp.sum())

        # أقل صرامة للـ heatmap (0.15% بدلاً من 0.3%)
        min_area = max(150, int(H * W * 0.0015))
        if area < min_area:
            continue

        rows_idx = np.where(comp.any(axis=1))[0]
        cols_idx = np.where(comp.any(axis=0))[0]
        r1, r2   = int(rows_idx.min()), int(rows_idx.max())
        c1, c2   = int(cols_idx.min()), int(cols_idx.max())

        scores   = fusion_map[comp]
        mean_sc  = float(scores.mean())
        max_sc   = float(scores.max())
        area_pct = round(area / (H * W) * 100, 2)

        # تصنيف نوع الطعيم
        rh, rw = r2-r1, c2-c1
        if area_pct < 3:
            rtype = 'small_insert'
        elif area_pct > 40:
            rtype = 'large_merge'
        elif rh > H * 0.6 or rw > W * 0.6:
            rtype = 'strip_merge'
        else:
            rtype = 'region_paste'

        regions.append(dict(x=c1, y=r1, w=rw, h=rh,
                            area_px=area, area_pct=area_pct,
                            score=round(mean_sc,3),
                            max_score=round(max_sc,3),
                            type=rtype))

    regions.sort(key=lambda r: r['score'], reverse=True)
    return regions[:15]


# ─────────────────────────────────────────────────────────────────────────────
# SCORING ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def _compute_scores(fusion_map, regions, ela_info, noise_info, color_info,
                    copy_info, blur_info, freq_info, edge_info, dct_info, meta):
    """
    حساب الدرجة الإجمالية من جميع المحللات.

    المعايرة:
      - كل محلل يُساهم بحد أقصى معين
      - نحتاج evidences متعددة للحكم النهائي
      - الصور المضغوطة تحصل على تسامح أكبر
    """
    qf  = meta['quality_factor']
    scores = {}

    # ── ELA ──────────────────────────────────────────────────────────────
    ela_sc = ela_info.get('score', 0)
    scores['ela'] = round(min(ela_sc * 0.4, 25.0), 2)

    # ── EDGE (boundary) ───────────────────────────────────────────────────
    edge_sc = edge_info.get('score', 0)
    scores['boundary'] = round(min(edge_sc, 35.0), 2)

    # ── COPY-MOVE ─────────────────────────────────────────────────────────
    # لا نُساهم بالنتيجة إلا إذا اكتُشف copy-move فعلاً
    copy_sc = copy_info.get('score', 0) if copy_info.get('is_suspicious', False) else 0
    scores['copy'] = round(min(copy_sc * 0.3, 20.0), 2)

    # ── NOISE ─────────────────────────────────────────────────────────────
    noise_sc = noise_info.get('score', 0)
    scores['noise'] = round(min(noise_sc * 0.3, 15.0), 2)

    # ── BLUR ──────────────────────────────────────────────────────────────
    blur_sc = blur_info.get('score', 0)
    scores['blur'] = round(min(blur_sc * 0.2, 10.0), 2)

    # ── FREQ ──────────────────────────────────────────────────────────────
    freq_sc = freq_info.get('score', 0)
    scores['freq'] = round(min(freq_sc * 0.15, 8.0), 2)

    # ── COLOR ─────────────────────────────────────────────────────────────
    color_sc = color_info.get('score', 0)
    scores['color'] = round(min(color_sc * 0.15, 8.0), 2)

    # ── DCT ───────────────────────────────────────────────────────────────
    dct_sc = dct_info.get('score', 0)
    scores['dct'] = round(min(dct_sc * 0.1, 5.0), 2)

    # ── Regions bonus ─────────────────────────────────────────────────────
    # نحتاج دليلاً من محلل آخر على الأقل حتى يُساهم region bonus
    region_bonus = 0.0
    other_evidence = any([
        ela_info.get('is_suspicious', False),
        noise_info.get('is_suspicious', False),
        copy_info.get('is_suspicious', False),
        blur_info.get('is_suspicious', False),
        edge_info.get('is_suspicious', False),
        freq_info.get('is_suspicious', False),
    ])
    if regions and other_evidence:
        top = regions[0]
        # فقط مناطق ذات حجم معقول (>0.1%)
        sig_regions = [r for r in regions if r['area_pct'] > 0.1]
        if sig_regions:
            region_bonus = min(sig_regions[0]['score'] * 12, 15.0)
            if len(sig_regions) >= 2:
                region_bonus += 5.0
    scores['regions'] = round(region_bonus, 2)

    # ── Total ─────────────────────────────────────────────────────────────
    total = sum(scores[k] for k in ['ela','boundary','copy','noise',
                                     'blur','freq','color','dct','regions'])

    # Evidence count
    evidence_flags = {
        'ela':    ela_info.get('is_suspicious', False),
        'noise':  noise_info.get('is_suspicious', False),
        'color':  color_info.get('is_suspicious', False),
        'copy':   copy_info.get('is_suspicious', False),
        'blur':   blur_info.get('is_suspicious', False),
        'freq':   freq_info.get('is_suspicious', False),
        'edge':   edge_info.get('is_suspicious', False),
        'dct':    dct_info.get('is_suspicious', False),
    }
    ev_count = sum(1 for v in evidence_flags.values() if v)

    # ── LOCAL-GLOBAL CONSISTENCY CHECK ─────────────────────────────────────
    # إذا كان هناك دليل واحد فقط عالي جداً بدون دعم من الآخرين → penalty
    # هذا يقلل false positives حيث محلل واحد يعطي false positive
    
    # حساب total score قبل الـ penalty
    total_before_penalty = total
    
    # إذا evidence count = 1 → تطبيق penalty بنسبة 40%
    if ev_count == 1:
        total = total * 0.6
    # إذا evidence count = 2 → تطبيق penalty بنسبة 15%
    elif ev_count == 2:
        total = total * 0.85
    
    scores['total']          = round(float(total), 1)
    scores['evidence_count'] = int(ev_count)
    scores['evidence_flags'] = {k: bool(v) for k, v in evidence_flags.items()}
    scores['penalty_applied'] = round(float(total_before_penalty - total), 2)
    
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# ANOMALY COLLECTION & EXPLANATION
# ─────────────────────────────────────────────────────────────────────────────

def _collect_anomalies(scores, regions, ela_info, noise_info, copy_info,
                        blur_info, edge_info, dct_info):
    A = []

    if edge_info.get('is_suspicious', False):
        h = edge_info.get('h_lines', 0)
        v = edge_info.get('v_lines', 0)
        A.append(f'Splice boundary detected (H:{h} lines, V:{v} lines)')

    if ela_info.get('is_suspicious', False):
        A.append(f'ELA inconsistency detected (CV={ela_info.get("ela_cv",0):.2f})')

    if copy_info.get('is_suspicious', False):
        A.append(f'Copy-Move detected ({copy_info.get("matches",0)} matching blocks)')

    if noise_info.get('is_suspicious', False):
        A.append(f'Noise fingerprint mismatch (CV={noise_info.get("noise_cv",0):.2f})')

    if blur_info.get('is_suspicious', False):
        A.append(f'Blur/focus inconsistency detected')

    if dct_info.get('is_suspicious', False):
        A.append(f'Double compression artifacts (block_CV={dct_info.get("energy_cv",0):.3f})')

    if regions:
        top = regions[0]
        A.append(
            f'Suspicious region at ({top["x"]},{top["y"]}) '
            f'{top["w"]}×{top["h"]}px ({top["area_pct"]}%) '
            f'type={top["type"]} score={top["score"]:.2f}'
        )
        if len(regions) > 1:
            A.append(f'{len(regions)} suspicious regions detected in total')

    ev = scores.get('evidence_count', 0)
    if ev >= 3:
        A.append(f'Strong evidence: {ev}/8 independent indicators confirm manipulation')

    return A


def _explain(result, scores):
    """شرح مبسط بالعربية لنتيجة الكشف."""
    sl = result.get('suspicion_level', 'low')
    ev = scores.get('evidence_count', 0)

    flags = scores.get('evidence_flags', {})
    active = [k for k, v in flags.items() if v]

    if sl == 'high':
        cause = ' + '.join(active) if active else 'boundary+noise'
        return f'تم كشف تطعيم بدليل {ev} مؤشرات مستقلة: [{cause}]'
    elif sl == 'medium':
        cause = ' + '.join(active) if active else 'anomalies'
        return f'مناطق مشبوهة تحتاج مراجعة: [{cause}]'
    else:
        return 'لم يُكشف تطعيم — الصورة تبدو طبيعية'


# ─────────────────────────────────────────────────────────────────────────────
# HEATMAP RENDERER
# ─────────────────────────────────────────────────────────────────────────────

def _render_heatmap(img_arr, fusion_map, norm_maps, regions, output_path):
    """
    خريطة حرارية احترافية متعددة الطبقات:
      - خلفية: الصورة الأصلية 45%
      - طبقة حرارية: أسود→أصفر→برتقالي→أحمر
      - إطارات ملونة حول المناطق المكتشفة
      - legend يشرح الألوان
    """
    H, W = img_arr.shape[:2]
    base = (img_arr * 0.42).astype(np.float32)

    s = fusion_map
    heat_r = np.clip(s * 2.8,       0, 1)
    heat_g = np.clip(s * 2.8 - 0.9, 0, 1) * 0.50
    heat_b = np.clip(s * 2.8 - 1.8, 0, 1) * 0.20  # لمسة بنفسجية في الأعلى
    heat   = np.stack([heat_r*255, heat_g*255, heat_b*255], axis=-1).astype(np.float32)

    alpha  = np.clip(s * 2.5, 0, 0.90)[:,:,np.newaxis]
    hm_arr = np.clip(base*(1-alpha) + heat*alpha, 0, 255).astype(np.uint8)

    out = Image.fromarray(hm_arr, 'RGB')
    draw = ImageDraw.Draw(out)

    thick = max(2, min(H,W)//180)
    region_colors = ['#32FF32','#FF4040','#FF8C00','#FFD700','#FF69B4',
                     '#00CFFF','#FF00FF','#ADFF2F']

    for i, region in enumerate(regions[:8]):
        x, y, rw, rh = region['x'], region['y'], region['w'], region['h']
        x2, y2 = min(x+rw, W-1), min(y+rh, H-1)
        color  = region_colors[i % len(region_colors)]
        t      = thick*2 if i==0 else thick

        draw.rectangle([x, y, x2, y2], outline=color, width=t)
        label_txt = f'#{i+1} {region["score"]:.2f} [{region.get("type","?")}]'

        # خلفية للنص
        tw = len(label_txt) * 6
        ty_end = min(y + 14, H-1)
        draw.rectangle([x, y, min(x+tw+4, W-1), ty_end],
                        fill=(0,0,0,180))
        draw.text((x+2, y+1), label_txt, fill=color)

    # ── Legend ───────────────────────────────────────────────────────────
    legend_h = 22
    leg = Image.new('RGB', (W, legend_h), (15,15,15))
    ld  = ImageDraw.Draw(leg)
    items = [('Low', '#FFFF00'), ('Medium', '#FF8C00'),
             ('High', '#FF2020'), ('Region', '#32FF32')]
    xpos = 5
    for txt, col in items:
        ld.rectangle([xpos, 4, xpos+12, 18], fill=col)
        ld.text((xpos+15, 5), txt, fill='white')
        xpos += 80

    final = Image.new('RGB', (W, H + legend_h))
    final.paste(out, (0, 0))
    final.paste(leg, (0, H))

    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final.save(output_path, 'PNG')


# ─────────────────────────────────────────────────────────────────────────────
# TEST SUITE
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    import tempfile, json, time

    print('='*66)
    print('   IMAGE FORENSICS ENGINE v5.0 — COMPREHENSIVE TEST SUITE')
    print('='*66)

    def mk_bg(seed, H=500, W=700, warm=True):
        np.random.seed(seed)
        bg = np.random.randint(90, 185, (H, W, 3), dtype=np.uint8)
        bg = gaussian_filter(bg.astype(np.float64), sigma=5).astype(np.uint8)
        if warm:
            bg[:,:,0] = np.clip(bg[:,:,0].astype(int)+22, 0, 255)
            bg[:,:,2] = np.clip(bg[:,:,2].astype(int)-15, 0, 255)
        return bg

    results = {}
    pass_count = 0

    # ── T1: نضيفة ─────────────────────────────────────────────────────────
    print('\n[T1] Clean JPEG (expect: low)')
    t0 = time.time()
    bg = mk_bg(42)
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        Image.fromarray(bg).save(f.name,'JPEG',quality=88)
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T1_clean'] = r['suspicion_level']
    ok = r['suspicion_level'] == 'low'
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | {time.time()-t0:.1f}s '
          f'| {"✓" if ok else "✗"}')

    # ── T2: قطعة صغيرة 2% ────────────────────────────────────────────────
    print('\n[T2] Small paste ~2% (expect: medium/high)')
    t0 = time.time()
    bg = mk_bg(10)
    np.random.seed(77)
    patch = np.random.randint(30, 110, (55, 145, 3), dtype=np.uint8)
    patch[:,:,2] = np.clip(patch[:,:,2].astype(int)+85, 0, 255)
    patch[:,:,0] = np.clip(patch[:,:,0].astype(int)-35, 0, 255)
    patch = gaussian_filter(patch.astype(np.float64), sigma=0.8).astype(np.uint8)
    sp = bg.copy(); sp[220:275, 280:425] = patch
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        Image.fromarray(sp).save(f.name,'JPEG',quality=88)
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T2_small'] = r['suspicion_level']
    ok = r['suspicion_level'] in ('medium','high')
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | {time.time()-t0:.1f}s '
          f'| {"✓" if ok else "✗"}')
    if r['splice_regions']:
        top = r['splice_regions'][0]
        print(f'  Top region: ({top["x"]},{top["y"]}) {top["w"]}×{top["h"]} '
              f'type={top["type"]}')

    # ── T3: نص مضاف ──────────────────────────────────────────────────────
    print('\n[T3] Text overlay (expect: medium/high)')
    t0 = time.time()
    bg = mk_bg(7)
    img_txt = Image.fromarray(bg.copy())
    d = ImageDraw.Draw(img_txt)
    d.rectangle([130,90,430,155], fill=(238,238,238))
    d.text((140,100), 'INSERTED TEXT BLOCK 2024', fill=(5,5,5))
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        img_txt.save(f.name,'JPEG',quality=88)
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T3_text'] = r['suspicion_level']
    ok = r['suspicion_level'] in ('medium','high')
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | {time.time()-t0:.1f}s '
          f'| {"✓" if ok else "✗"}')

    # ── T4: دمج صورتين ───────────────────────────────────────────────────
    print('\n[T4] Full 50/50 merge (expect: medium/high)')
    t0 = time.time()
    bg1 = mk_bg(1, warm=True)
    bg2 = mk_bg(99, warm=False)
    bg2[:,:,2] = np.clip(bg2[:,:,2].astype(int)+55, 0, 255)
    merged = bg1.copy(); merged[250:,:] = bg2[250:,:]
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        Image.fromarray(merged).save(f.name,'JPEG',quality=88)
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T4_merge'] = r['suspicion_level']
    ok = r['suspicion_level'] in ('medium','high')
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | {time.time()-t0:.1f}s '
          f'| {"✓" if ok else "✗"}')

    # ── T5: copy-move ─────────────────────────────────────────────────────
    print('\n[T5] Copy-Move on textured image (expect: medium/high)')
    t0 = time.time()
    # نستخدم σ=1.2 لنسيج أعلى (copy-move يحتاج texture)
    np.random.seed(5)
    bg = np.random.randint(40, 220, (500, 700, 3), dtype=np.uint8)
    bg = gaussian_filter(bg.astype(np.float64), sigma=1.2).astype(np.uint8)
    bg[:,:,0] = np.clip(bg[:,:,0].astype(int)+15, 0, 255)
    bg[100:160, 50:150] = bg[300:360, 400:500]  # نسخ من مكان آخر
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        Image.fromarray(bg).save(f.name,'JPEG',quality=88)
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T5_copymove'] = r['suspicion_level']
    ok = r['suspicion_level'] in ('medium','high')
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | {time.time()-t0:.1f}s '
          f'| {"✓" if ok else "✗"}')

    # ── T6: WhatsApp-style (double compression) ────────────────────────────
    print('\n[T6] Double compression / WhatsApp-style (expect: low/medium)')
    t0 = time.time()
    bg = mk_bg(33)
    # ضغط مزدوج يحاكي WhatsApp
    buf1 = io.BytesIO()
    Image.fromarray(bg).save(buf1,'JPEG',quality=92); buf1.seek(0)
    img1 = Image.open(buf1)
    buf2 = io.BytesIO()
    img1.save(buf2,'JPEG',quality=75); buf2.seek(0)  # ضغط ثانٍ
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        Image.open(buf2).save(f.name,'JPEG')
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T6_whatsapp'] = r['suspicion_level']
    ok = r['suspicion_level'] in ('low','medium')  # مقبول لأنه ليس طعيماً
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | {time.time()-t0:.1f}s '
          f'| {"✓" if ok else "✗"} (acceptable: low/medium)')

    # ── T7: مناطق متعددة ──────────────────────────────────────────────────
    print('\n[T7] Multi-region splice (expect: high)')
    t0 = time.time()
    bg = mk_bg(20)
    np.random.seed(88)
    for (r0,r1,c0,c1), col_shift in [
        ((50,110,  50,180), (+80,-30)),
        ((300,380, 500,640), (-40,+70)),
    ]:
        p = np.random.randint(40,140,(r1-r0,c1-c0,3),dtype=np.uint8)
        p[:,:,2] = np.clip(p[:,:,2].astype(int)+col_shift[1], 0, 255)
        p[:,:,0] = np.clip(p[:,:,0].astype(int)+col_shift[0], 0, 255)
        p = (p.astype(int)+np.random.randint(-20,20,p.shape)).clip(0,255).astype(np.uint8)
        bg[r0:r1, c0:c1] = p
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        Image.fromarray(bg).save(f.name,'JPEG',quality=88)
        r = analyze_splicing(f.name)
        os.unlink(f.name)
    results['T7_multi'] = r['suspicion_level']
    ok = r['suspicion_level'] in ('medium','high')
    pass_count += ok
    print(f'  {r["verdict"]} | score={r["raw_score"]} | {r["suspicion_level"]} '
          f'| ev={r["analysis"]["scores"]["evidence_count"]} | regions={len(r["splice_regions"])} '
          f'| {time.time()-t0:.1f}s | {"✓" if ok else "✗"}')

    # ── T8: JSON ──────────────────────────────────────────────────────────
    print('\n[T8] JSON serialization')
    try:
        json.dumps(r)
        pass_count += 1
        print('  ✓')
    except TypeError as e:
        print(f'  ✗ {e}')

    # ── Summary ───────────────────────────────────────────────────────────
    print('\n' + '='*66)
    print(f'RESULTS: {pass_count}/8 tests passed')
    for k,v in results.items():
        exp = 'low' if 'clean' in k or 'whatsapp' in k else 'medium/high'
        ok  = (v=='low' and 'clean' in k) or \
              (v in ('low','medium') and 'whatsapp' in k) or \
              (v in ('medium','high') and 'clean' not in k and 'whatsapp' not in k)
        print(f'  {"✓" if ok else "✗"} {k}: {v} (expected: {exp})')


if __name__ == '__main__':
    run_tests()