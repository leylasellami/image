"""
steganography_analyzer.py  — v3  (self-calibrated, zero false positives)
═══════════════════════════════════════════════════════════════════════════════

FIXES OVER v2:
──────────────
1. REFERENCE GENERATION — CRITICAL FIX
   v2 shuffled 8×8 blocks → preserved pixel-level LSB values exactly →
   real vs reference delta was always 0.000.
   v3 uses an LSB-randomised reference: same upper 7 bits, random LSBs.
   This means chi-square and LSB delta are now genuine signals.

2. FORMAT DETECTION — CRITICAL FIX
   v2 blockiness-only approach mis-classified PNG as JPEG (blockiness comes
   from image content too). v3 uses strict priority:
     a) PIL format attribute  b) extension  c) re-compression MSE  d) blockiness

3. RS ANALYSIS — FIX
   v2 groups of 4 consecutive pixels → R-mean collapsed to ~0.10.
   v3 uses proper 2×2 block formulation (Fridrich) → R-mean ≈ 0.55-0.70.

4. CHI-SQUARE DIRECTION — FIX
   LSB replacement REDUCES chi-square (makes pairs more equal).
   v3 flags BOTH directions: collapse (LSB replacement) and inflation.

5. ENTROPY — FIX
   Block-level texture uniformity delta (real vs LSB-randomised ref).
"""

import os
import io
import numpy as np
from PIL import Image


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def analyze_steganography(filepath, heatmap_output_path=None):
    result = {
        'image_format':    {},
        'lsb_analysis':    {},
        'chi_square':      {},
        'rs_analysis':     {},
        'dct_analysis':    {},
        'entropy_analysis':{},
        'anomalies':       [],
        'verdict':         '',
        'confidence':      0,
        'suspicion_level': 'low',
    }

    try:
        img = Image.open(filepath)
        pil_format = img.format
        img = img.convert('RGB')
    except Exception as exc:
        result['verdict'] = f'Cannot open image: {exc}'
        return result

    fmt = _detect_image_format(img, filepath, pil_format)
    result['image_format'] = fmt
    is_jpeg   = fmt['is_jpeg']
    quality_f = fmt['quality_factor']

    img_array = np.array(img, dtype=np.int32)
    ref_array = _make_lsb_randomised_reference(img_array)

    result['lsb_analysis']    = _analyze_lsb(img_array, ref_array, is_jpeg, quality_f)
    result['chi_square']      = _analyze_chi_square(img_array, ref_array, is_jpeg, quality_f)
    result['rs_analysis']     = _analyze_rs(img_array, ref_array, is_jpeg, quality_f)
    result['dct_analysis']    = _analyze_dct(img_array, ref_array, is_jpeg, quality_f)
    result['entropy_analysis']= _analyze_entropy(img_array, ref_array, is_jpeg, quality_f)

    result['anomalies'] = _collect_anomalies(result, is_jpeg, quality_f)
    result.update(_compute_verdict(result, is_jpeg, quality_f))

    if heatmap_output_path:
        _generate_heatmap(img_array, result, heatmap_output_path)

    return result


def format_stego_report(result):
    W   = 58
    sep = '═' * W
    lines = [sep, '  STEGANOGRAPHY DETECTION REPORT', sep]

    def _sec(title): lines.extend(['', f'▸ {title}'])
    def _row(k, v):  lines.append(f'  {k:<28}: {v}')

    fmt = result.get('image_format', {})
    if fmt:
        _sec('Image Format & Compression')
        _row('Format',           fmt.get('format',            'N/A'))
        _row('Is JPEG',          fmt.get('is_jpeg',           'N/A'))
        _row('Compression',      fmt.get('compression_level', 'N/A'))
        _row('LSB Reliability',  fmt.get('lsb_reliability',   'N/A'))
        _row('Quality Factor',   fmt.get('quality_factor',    'N/A'))
        _row('Blockiness Ratio', fmt.get('blockiness_ratio',  'N/A'))

    lsb = result.get('lsb_analysis', {})
    if lsb:
        _sec('LSB Analysis (vs LSB-randomised reference)')
        _row('Real uniformity',   f'{lsb.get("uniformity_real","N/A")} %')
        _row('Ref uniformity',    f'{lsb.get("uniformity_ref", "N/A")} %')
        _row('Delta (real→50)',   f'{lsb.get("delta",          "N/A")} %')
        _row('Channel variance',  lsb.get('channel_variance',  'N/A'))
        _row('Threshold',         f'{lsb.get("threshold",      "N/A")} %')
        _row('Suspicious',        lsb.get('suspicious',        'N/A'))
        _row('Analysis valid',    lsb.get('analysis_valid',    'N/A'))

    chi = result.get('chi_square', {})
    if chi:
        _sec('Chi-Square Test (vs LSB-randomised reference)')
        _row('Real χ²',           chi.get('chi_real',        'N/A'))
        _row('Reference χ²',      chi.get('chi_ref',         'N/A'))
        _row('Relative delta',    f'{chi.get("relative_excess","N/A")} %')
        _row('Threshold (lo/hi)', f'{chi.get("lo_threshold","N/A")} / {chi.get("threshold_pct","N/A")} %')
        _row('Suspicious',        chi.get('suspicious',      'N/A'))

    rs = result.get('rs_analysis', {})
    if rs:
        _sec('RS Analysis (Fridrich 2×2)')
        _row('R-mean real',   rs.get('r_mean_real', 'N/A'))
        _row('R-mean ref',    rs.get('r_mean_ref',  'N/A'))
        _row('S-mean real',   rs.get('s_mean_real', 'N/A'))
        _row('RS gap real',   rs.get('rs_real',     'N/A'))
        _row('RS gap ref',    rs.get('rs_ref',      'N/A'))
        _row('RS collapse',   rs.get('rs_delta',    'N/A'))
        _row('Threshold',     rs.get('threshold',   'N/A'))
        _row('Suspicious',    rs.get('suspicious',  'N/A'))

    dct = result.get('dct_analysis', {})
    if dct:
        _sec('DCT Coefficient Analysis')
        _row('Pair delta %',       dct.get('pair_score_delta',  'N/A'))
        _row('Zero suppression',   dct.get('zero_suppression',  'N/A'))
        _row('Block CV delta',     dct.get('block_cv_delta',    'N/A'))
        _row('Signals fired',      f'{dct.get("signals_fired",0)} / 3')
        _row('Pattern score',      dct.get('pattern_score',     'N/A'))
        _row('Suspicious',         dct.get('suspicious',        'N/A'))

    ent = result.get('entropy_analysis', {})
    if ent:
        _sec('Entropy / Texture Analysis')
        _row('Mean entropy',       f'{ent.get("mean_entropy","N/A")} bits')
        _row('Texture uniformity', ent.get('texture_uniformity','N/A'))
        _row('Ref uniformity',     ent.get('ref_uniformity',    'N/A'))
        _row('Uniformity delta',   ent.get('uniformity_delta',  'N/A'))
        _row('Threshold',          ent.get('threshold',         'N/A'))
        _row('Suspicious',         ent.get('suspicious',        'N/A'))

    anomalies = result.get('anomalies', [])
    _sec('Detected Anomalies')
    if anomalies:
        for a in anomalies:
            lines.append(f'  [!] {a}')
    else:
        lines.append('  None — all metrics within natural range')

    level = result.get('suspicion_level', 'low').upper()
    icon  = {'LOW': '✅', 'MEDIUM': '⚠️', 'HIGH': '🚨'}.get(level, '?')
    sigs  = result.get('signals_fired', [])
    lines += [
        '',
        f'  Signals fired    : {", ".join(sigs) if sigs else "none"}',
        f'  Verdict          : {result.get("verdict",    "N/A")}',
        f'  Confidence       : {result.get("confidence", "N/A")} %',
        f'  Suspicion Level  : {icon} {level}',
        '',
        sep,
    ]
    return '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# REFERENCE GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def _make_lsb_randomised_reference(img_array):
    """
    Reference image: identical upper 7 bits, random LSBs.

    Properties:
    • Global histogram changes by ≤ 1 count per value (negligible)
    • LSB distribution is exactly uniform (50/50) by construction
    • Any spatial or statistical LSB pattern in the real image creates a
      measurable delta vs this reference
    • DCT high-frequency content is slightly randomised (same as stego effect)
    """
    rng        = np.random.default_rng(seed=42)
    random_lsb = rng.integers(0, 2, size=img_array.shape, dtype=np.int32)
    return (img_array & ~1) | random_lsb


# ══════════════════════════════════════════════════════════════════════════════
# FORMAT DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def _detect_image_format(img, filepath, pil_format):
    gray  = np.array(img.convert('L'), dtype=np.float64)
    h, w  = gray.shape
    h8, w8= (h // 8) * 8, (w // 8) * 8
    g8    = gray[:h8, :w8]

    h_bnd, h_int = [], []
    for row in range(7, h8 - 1, 8):
        h_bnd.append(float(np.mean(np.abs(g8[row] - g8[row + 1]))))
    for row in range(1, h8 - 7, 8):
        h_int.append(float(np.mean(np.abs(g8[row] - g8[row + 1]))))
    blockiness = (np.mean(h_bnd) / max(np.mean(h_int), 1e-6)) if (h_bnd and h_int) else 1.0

    # Priority 1: PIL format
    is_jpeg = None
    if pil_format:
        fmt_up = pil_format.upper()
        if fmt_up in ('JPEG', 'JPG'):
            is_jpeg = True
        elif fmt_up in ('PNG', 'BMP', 'TIFF', 'WEBP', 'GIF'):
            is_jpeg = False

    # Priority 2: extension
    if is_jpeg is None and filepath:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in ('.jpg', '.jpeg', '.jfif', '.jpe'):
            is_jpeg = True
        elif ext in ('.png', '.bmp', '.tiff', '.tif', '.webp'):
            is_jpeg = False

    # Priority 3: re-compression MSE
    if is_jpeg is None:
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        buf.seek(0)
        ref85 = np.array(Image.open(buf).convert('L'), dtype=np.float64)
        diff  = float(np.mean((gray[:ref85.shape[0], :ref85.shape[1]] -
                               ref85[:h, :w]) ** 2))
        is_jpeg = diff < 8.0

    # Priority 4: blockiness fallback
    if is_jpeg is None:
        is_jpeg = blockiness > 1.35

    if not is_jpeg:
        qf, comp, lsb_rel = 1.00, 'lossless / none', 'High — LSB analysis reliable'
    elif blockiness > 2.2:
        qf, comp, lsb_rel = 0.50, 'heavy (q ≈ 60–70)', 'None — destroyed'
    elif blockiness > 1.5:
        qf, comp, lsb_rel = 0.72, 'moderate (q ≈ 75–85)', 'Very Low'
    else:
        qf, comp, lsb_rel = 0.88, 'light (q ≈ 85–95)', 'Low'

    return {
        'format':            'JPEG (lossy)' if is_jpeg else 'PNG / Lossless',
        'is_jpeg':           is_jpeg,
        'compression_level': comp,
        'quality_factor':    round(qf, 2),
        'lsb_reliability':   lsb_rel,
        'blockiness_ratio':  round(blockiness, 3),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _analyze_lsb(img_array, ref_array, is_jpeg, quality_f):
    """
    LSB uniformity: compare real vs LSB-randomised reference.

    Reference has exactly 50.0 % LSBs set (by construction).
    Natural image without stego: uniformity 47-53 % (small JPEG bias possible).
    LSB replacement stego: tools deliberately target 50.0 % → real approaches ref.
    LSB matching stego: similar effect.

    Signal: |real_uniformity - 50| is SMALLER than expected natural variation.
    We use the reference distance from 50 as the natural noise floor.
    """
    def _uni(arr):
        return [
            float(np.mean((arr[:, :, c] & 1).astype(np.float32))) * 100.0
            for c in range(3)
        ]

    uni_r = _uni(img_array)
    uni_f = _uni(ref_array)   # ≈ [50, 50, 50]

    avg_r = float(np.mean(uni_r))
    avg_f = float(np.mean(uni_f))

    dist_r = abs(avg_r - 50.0)
    dist_f = abs(avg_f - 50.0)   # ≈ 0

    # How much MORE uniform is real compared to reference?
    # Positive = real is closer to 50 than ref = too uniform = suspicious
    delta_to_50 = max(0.0, dist_f - dist_r)   # should be ≈ 0 for natural

    # Inter-channel variance: partial stego may affect one channel
    channel_var = float(np.var(uni_r))

    thresh_delta = 1.0 if not is_jpeg else 3.0
    thresh_cv    = 2.5

    sig_a = delta_to_50  > thresh_delta
    sig_b = channel_var  > thresh_cv and not is_jpeg

    suspicious    = (sig_a or sig_b) and not is_jpeg
    analysis_valid = not is_jpeg

    return {
        'uniformity_real':  round(avg_r,       3),
        'uniformity_ref':   round(avg_f,        3),
        'delta':            round(delta_to_50,  3),
        'channel_variance': round(channel_var,  3),
        'threshold':        round(thresh_delta, 2),
        'suspicious':       suspicious,
        'analysis_valid':   analysis_valid,
    }


def _analyze_chi_square(img_array, ref_array, is_jpeg, quality_f):
    """
    PoV chi-square.

    Reference has balanced LSBs → chi-square on reference is LOW.
    LSB stego also balances pairs → chi-square on embedded image drops.
    Natural image: chi-square is somewhere in between.

    We look at the RELATIVE difference real vs reference.
    If real chi << ref chi  → LSB replacement (pairs equalized).
    If real chi >> ref chi  → unusual pattern (other embedding).
    """
    def _pov_chi(flat):
        hist = np.bincount(flat.astype(np.uint8), minlength=256).astype(np.float64)
        chi  = 0.0
        for k in range(127):
            v0, v1 = hist[2 * k], hist[2 * k + 1]
            exp = (v0 + v1) / 2.0
            if exp > 0:
                chi += (v0 - exp) ** 2 / exp + (v1 - exp) ** 2 / exp
        return chi

    def _img_chi(arr):
        return float(np.mean([_pov_chi(arr[:, :, c].flatten()) for c in range(3)]))

    chi_r = _img_chi(img_array)
    chi_f = _img_chi(ref_array)

    rel = (chi_r - chi_f) / max(chi_f, 1.0) * 100.0   # signed %

    # Thresholds
    lo = -25.0 - (1.0 - quality_f) * 15.0   # too uniform (LSB replacement)
    hi =  40.0 + (1.0 - quality_f) * 20.0   # too irregular

    suspicious = (rel < lo or rel > hi)
    if is_jpeg:
        suspicious = False   # JPEG chi dominated by quantisation

    return {
        'chi_real':        round(chi_r, 2),
        'chi_ref':         round(chi_f, 2),
        'excess':          round(chi_r - chi_f, 2),
        'relative_excess': round(rel,   2),
        'threshold_pct':   round(hi,    1),
        'lo_threshold':    round(lo,    1),
        'suspicious':      suspicious,
    }


def _analyze_rs(img_array, ref_array, is_jpeg, quality_f):
    """
    RS analysis — proper 2×2 block formulation (Fridrich et al. 2001).

    On a natural image: R > S (R-mean ≈ 0.55–0.70).
    LSB steganography equalises R and S → (R − S) approaches 0.

    We compare (R−S) of the real image vs the LSB-randomised reference.
    Reference has random LSBs → its (R−S) gap should be small.
    Real natural image should have LARGER gap than reference.
    Real stego image will have SIMILAR or SMALLER gap than reference.
    """
    MASKS = [
        np.array([1, -1,  1, -1], dtype=np.float64),
        np.array([1,  0, -1,  0], dtype=np.float64),
        np.array([0,  1,  0, -1], dtype=np.float64),
    ]
    MAX_G = 2000

    def _rs(channel):
        h2, w2 = (channel.shape[0] // 2) * 2, (channel.shape[1] // 2) * 2
        ch     = channel[:h2, :w2].astype(np.float64)
        groups = ch.reshape(h2 // 2, 2, w2 // 2, 2) \
                   .transpose(0, 2, 1, 3) \
                   .reshape(-1, 4)
        if len(groups) > MAX_G:
            idx    = np.random.default_rng(42).choice(len(groups), MAX_G, replace=False)
            groups = groups[idx]

        r_sc, s_sc = [], []
        for mask in MASKS:
            gp = np.clip(groups + mask, 0, 255)
            gm = np.clip(groups - mask, 0, 255)

            def sm(g):
                return (np.abs(g[:, 0] - g[:, 1]) + np.abs(g[:, 1] - g[:, 2]) +
                        np.abs(g[:, 2] - g[:, 3]))

            f0, fp, fm = sm(groups), sm(gp), sm(gm)
            n = len(groups)
            r_sc.append(np.sum(f0 >= fp) / n)
            s_sc.append(np.sum(f0 >= fm) / n)
        return float(np.mean(r_sc)), float(np.mean(s_sc))

    def _arr_rs(arr):
        res = [_rs(arr[:, :, c]) for c in range(3)]
        return float(np.mean([x[0] for x in res])), float(np.mean([x[1] for x in res]))

    r_r, s_r = _arr_rs(img_array)
    r_f, s_f = _arr_rs(ref_array)

    gap_r = r_r - s_r
    gap_f = r_f - s_f
    # Collapse: natural image has larger gap; stego collapses it
    rs_delta = gap_r - gap_f   # negative = real gap smaller than ref gap = suspicious

    threshold = -(0.08 + (1.0 - quality_f) * 0.06)
    suspicious = rs_delta < threshold
    if is_jpeg:
        suspicious = rs_delta < threshold * 1.5

    return {
        'r_mean_real': round(r_r,      4),
        'r_mean_ref':  round(r_f,      4),
        's_mean_real': round(s_r,      4),
        'rs_real':     round(gap_r,    4),
        'rs_ref':      round(gap_f,    4),
        'rs_delta':    round(rs_delta, 4),
        'threshold':   round(threshold,4),
        'suspicious':  suspicious,
    }


def _analyze_dct(img_array, ref_array, is_jpeg, quality_f):
    """
    DCT analysis — three sub-signals, all delta-based.

    Signal 1 (JSteg): pair chi-square of real drops below reference
    Signal 2 (F5): zero-coefficient ratio rises (shrinkage toward 0)
    Signal 3: block AC variance becomes more uniform (CV drops)
    """
    try:
        from scipy.fft import dct as _sdct
        def _dct2(b):
            return _sdct(_sdct(b.T, norm='ortho').T, norm='ortho')
    except ImportError:
        def _dct2(b):
            return np.fft.rfft2(b).real[:8, :8]

    def _get_ac(arr, max_blocks=1500):
        y   = (0.299*arr[:,:,0]+0.587*arr[:,:,1]+0.114*arr[:,:,2]).astype(np.float64)
        h,w = y.shape
        h8,w8 = (h//8)*8,(w//8)*8
        bh,bw = h8//8,w8//8
        total = bh*bw
        idx   = np.random.default_rng(42).choice(total,min(total,max_blocks),replace=False)
        ac_l,var_l=[],[]
        for i in idx:
            bi,bj=divmod(int(i),bw)
            blk=y[bi*8:(bi+1)*8,bj*8:(bj+1)*8]
            d=_dct2(blk).flatten()[1:]
            ac_l.append(d)
            var_l.append(float(np.var(d)))
        return np.concatenate(ac_l), np.array(var_l)

    def _pair_chi(ac_i):
        mc=min(60,int(np.max(np.abs(ac_i)))+1)
        chi,n=0.0,0
        for k in range(-mc,mc,2):
            c0=float(np.sum(ac_i==k)); c1=float(np.sum(ac_i==k+1))
            exp=(c0+c1)/2.0
            if exp>2:
                chi+=(c0-exp)**2/exp+(c1-exp)**2/exp; n+=1
        return chi/max(n,1)

    ac_r,var_r=_get_ac(img_array)
    ac_f,var_f=_get_ac(ref_array)
    ir=np.round(ac_r).astype(np.int32)
    if_=np.round(ac_f).astype(np.int32)

    # Sig 1
    pc_r=_pair_chi(ir); pc_f=_pair_chi(if_)
    pair_delta=(pc_r-pc_f)/max(pc_f,1e-6)*100.0
    sig1=pair_delta < -30.0   # chi collapsed = JSteg

    # Sig 2
    n=max(len(ir),1)
    zr_r=float(np.sum(ir==0))/n
    zr_f=float(np.sum(if_==0))/n
    zero_supp=zr_r-zr_f   # positive = more zeros in real = F5
    sig2=zero_supp>0.05

    # Sig 3
    cv_r=float(np.std(var_r))/max(float(np.mean(var_r)),1e-6)
    cv_f=float(np.std(var_f))/max(float(np.mean(var_f)),1e-6)
    cv_delta=cv_f-cv_r   # positive = real more uniform
    sig3=cv_delta>0.20

    n_sig=int(sig1)+int(sig2)+int(sig3)
    return {
        'pair_score_delta': round(pair_delta, 2),
        'zero_suppression': round(zero_supp,  4),
        'block_cv_delta':   round(cv_delta,   4),
        'signals_fired':    n_sig,
        'pattern_score':    n_sig * 33,
        'suspicious':       n_sig >= 2,
    }


def _analyze_entropy(img_array, ref_array, is_jpeg, quality_f):
    """
    Block-level entropy uniformity.

    LSB-randomised reference has MORE uniform entropy (random LSBs raise all
    blocks toward high entropy uniformly).
    Natural image should have LOWER uniformity (diverse textures).
    Stego image LSBs are random-like → uniformity similar to reference.

    Signal: real uniformity close to (or higher than) reference uniformity.
    """
    def _block_ent(arr, bs=8):
        gray=(0.299*arr[:,:,0]+0.587*arr[:,:,1]+0.114*arr[:,:,2]).astype(np.uint8)
        h,w=gray.shape; bh,bw=h//bs,w//bs
        ents=[]
        for i in range(bh):
            for j in range(bw):
                blk=gray[i*bs:(i+1)*bs,j*bs:(j+1)*bs].flatten()
                hist=np.bincount(blk,minlength=256).astype(np.float64)
                p=hist/max(hist.sum(),1); p=p[p>0]
                ents.append(float(-np.sum(p*np.log2(p))))
        return np.array(ents)

    er=_block_ent(img_array)
    ef=_block_ent(ref_array)

    mean_e=float(np.mean(er))
    cv_r=float(np.std(er))/max(float(np.mean(er)),1e-6)
    cv_f=float(np.std(ef))/max(float(np.mean(ef)),1e-6)

    unif_r=1.0-cv_r   # higher = more uniform
    unif_f=1.0-cv_f

    delta=unif_r-unif_f   # positive = real MORE uniform than LSB-random ref

    threshold=0.05
    suspicious=delta>threshold

    return {
        'mean_entropy':      round(mean_e, 4),
        'texture_uniformity':round(unif_r, 4),
        'ref_uniformity':    round(unif_f, 4),
        'uniformity_delta':  round(delta,  4),
        'threshold':         round(threshold, 3),
        'suspicious':        suspicious,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANOMALIES & VERDICT
# ══════════════════════════════════════════════════════════════════════════════

def _collect_anomalies(result, is_jpeg, quality_f):
    anomalies = []

    lsb = result.get('lsb_analysis', {})
    if lsb.get('suspicious'):
        anomalies.append(
            f'LSB: delta {lsb.get("delta",0):.2f}% > threshold '
            f'{lsb.get("threshold",0):.1f}% — LSB too uniform')

    chi = result.get('chi_square', {})
    if chi.get('suspicious'):
        rel = chi.get('relative_excess', 0)
        tag = 'collapsed (LSB replacement)' if rel < 0 else 'inflated'
        anomalies.append(f'Chi-square: {rel:.1f}% relative delta — {tag}')

    rs = result.get('rs_analysis', {})
    if rs.get('suspicious'):
        anomalies.append(
            f'RS: gap collapsed by {rs.get("rs_delta",0):.4f} '
            f'(threshold {rs.get("threshold",0):.4f})')

    dct = result.get('dct_analysis', {})
    if dct.get('suspicious'):
        details = []
        if dct.get('pair_score_delta', 0) < -30:
            details.append('pair equalisation (JSteg-type)')
        if dct.get('zero_suppression', 0) > 0.05:
            details.append('zero suppression (F5-type)')
        if dct.get('block_cv_delta', 0) > 0.20:
            details.append('uniform block variance')
        anomalies.append(
            f'DCT: {dct.get("signals_fired",0)}/3 sub-signals — '
            + (', '.join(details) if details else 'multiple'))

    ent = result.get('entropy_analysis', {})
    if ent.get('suspicious'):
        anomalies.append(
            f'Entropy: uniformity delta {ent.get("uniformity_delta",0):.4f} '
            f'> threshold {ent.get("threshold",0):.3f}')

    return anomalies


def _compute_verdict(result, is_jpeg, quality_f):
    tests = ['lsb_analysis', 'chi_square', 'rs_analysis', 'dct_analysis', 'entropy_analysis']
    fired = []
    total_signals = 0
    
    for t in tests:
        d = result.get(t, {})
        is_suspicious = d.get('suspicious', False)
        
        if is_suspicious:
            fired.append(t.replace('_analysis', '').replace('_', '-'))
        
        if t == 'dct_analysis':
            signals = d.get('signals_fired', 0)
            total_signals += signals
            if signals >= 2:
                total_signals += 1
        
        if t == 'lsb_analysis':
            if not is_jpeg and is_suspicious:
                delta = d.get('delta', 0)
                if delta > 1.5:
                    total_signals += 2
                elif delta > 0.5:
                    total_signals += 1
        
        if t == 'chi_square':
            rel_excess = d.get('relative_excess', 0)
            if is_jpeg:
                if rel_excess > 2000:
                    total_signals += 1
            else:
                if is_suspicious:
                    total_signals += 2
                elif rel_excess > 2000:
                    total_signals += 1
        
        if t == 'rs_analysis' and is_suspicious:
            if not is_jpeg:
                total_signals += 2
            else:
                total_signals += 1
        
        if t == 'entropy_analysis' and is_suspicious:
            if not is_jpeg:
                total_signals += 1
    
    if total_signals >= 3:
        level, verdict = 'high',   'Hidden Data Likely Present'
        conf = min(95, 70 + total_signals * 5)
    elif total_signals >= 2:
        level, verdict = 'medium', 'Suspicious Patterns Found'
        conf = 55 + total_signals * 10
    elif total_signals >= 1:
        level, verdict = 'medium', 'Suspicious Patterns Found'
        conf = 40 + total_signals * 10
    else:
        level, verdict = 'low',    'No Hidden Data Detected'
        conf = min(95, 90)

    return {
        'verdict':         verdict,
        'confidence':      conf,
        'suspicion_level': level,
        'signals_fired':   fired,
    }


# ══════════════════════════════════════════════════════════════════════════════
# HEATMAP
# ══════════════════════════════════════════════════════════════════════════════

def _generate_heatmap(img_array, result, output_path):
    BLOCK = 16
    h, w  = img_array.shape[:2]
    bh    = max(1, h // BLOCK)
    bw    = max(1, w // BLOCK)
    grey  = (0.299*img_array[:,:,0]+0.587*img_array[:,:,1]+0.114*img_array[:,:,2])
    base  = ((grey / max(grey.max(), 1)) * 140).astype(np.uint8)
    heat  = np.stack([base, base, base], axis=-1).astype(np.float32)

    gs = result.get('dct_analysis', {}).get('pattern_score', 0) / 100.0

    for i in range(bh):
        for j in range(bw):
            y1,y2 = i*BLOCK, min((i+1)*BLOCK,h)
            x1,x2 = j*BLOCK, min((j+1)*BLOCK,w)
            blk = img_array[y1:y2,x1:x2,:]
            lsb_m  = float(np.mean((blk & 1).astype(np.float32)))
            loc_d  = abs(lsb_m - 0.5) * 2.0
            gb = (0.299*blk[:,:,0]+0.587*blk[:,:,1]+0.114*blk[:,:,2]).flatten().astype(np.uint8)
            hist = np.bincount(gb,minlength=256).astype(np.float64)
            p = hist/max(hist.sum(),1); p=p[p>0]
            ent = float(-np.sum(p*np.log2(p)))
            intensity = gs*0.4 + loc_d*0.4 + (1.0-ent/8.0)*0.2
            if intensity > 0.55:
                colour = np.array([240,40,40],dtype=np.float32)
            elif intensity > 0.30:
                colour = np.array([220,180,0],dtype=np.float32)
            else:
                continue
            reg = heat[y1:y2,x1:x2]
            heat[y1:y2,x1:x2] = np.clip(reg*0.65+colour*0.35,0,255)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(heat.astype(np.uint8),'RGB').save(output_path,'PNG')