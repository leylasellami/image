import os
import struct
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS


def analyze_image(filepath):
    result = {
        'file': {},
        'exif': {'present': False, 'camera': {}, 'settings': {},
                 'gps': {}, 'software': {}, 'timestamps': {}, 'basic': {}},
        'jpeg_structure': {},
        'quantization': {},
        'huffman': {},
        'app_segments': {},
        'comments': [],
        'inconsistencies': [],
        'interpretation': [],
        'recommendations': [],
        'warnings': [],
        'suspicion_level': 'low'
    }

    file_size = os.path.getsize(filepath)
    result['file']['size_bytes'] = file_size

    try:
        img = Image.open(filepath)
    except Exception as e:
        result['warnings'].append(f'Cannot open image: {str(e)}')
        return result

    result['file']['format'] = img.format
    result['file']['mode'] = img.mode
    result['file']['width'] = img.width
    result['file']['height'] = img.height
    result['file']['bits_per_pixel'] = _get_bits_per_pixel(img)

    try:
        dpi = img.info.get('dpi', (72, 72))
        if dpi:
            result['file']['dpi_x'] = round(dpi[0], 1)
            result['file']['dpi_y'] = round(dpi[1], 1)
    except Exception:
        pass

    if img.format == 'JPEG':
        _parse_jpeg_structure(filepath, result)
        _estimate_jpeg_quality(filepath, result)
        _calculate_compression_ratio(result)

    _extract_exif_data(img, result)
    _detect_inconsistencies(result)
    _generate_interpretation(result)

    return result


def format_metadata_report(result):
    lines = []
    lines.append('=' * 55)
    lines.append('  METADATA ANALYSIS REPORT')
    lines.append('=' * 55)

    lines.append('')
    lines.append('[1. File Information]')
    f = result.get('file', {})
    lines.append(f'  Format            : {f.get("format", "N/A")}')
    lines.append(f'  Color Mode        : {f.get("mode", "N/A")}')
    lines.append(f'  Dimensions        : {f.get("width", "?")} x {f.get("height", "?")} px')
    lines.append(f'  Bits Per Pixel    : {f.get("bits_per_pixel", "N/A")}')
    if f.get('dpi_x'):
        lines.append(f'  Resolution        : {f["dpi_x"]} x {f["dpi_y"]} DPI')
    lines.append(f'  File Size         : {_format_file_size(f.get("size_bytes", 0))}')
    if f.get('estimated_quality'):
        lines.append(f'  Est. JPEG Quality : {f["estimated_quality"]}%')
    if f.get('compression_ratio'):
        lines.append(f'  Compression Ratio : {f["compression_ratio"]}:1')
    if f.get('has_thumbnail') is not None:
        lines.append(f'  Embedded Thumbnail: {"Yes" if f["has_thumbnail"] else "No"}')

    jpeg = result.get('jpeg_structure', {})
    if jpeg:
        lines.append('')
        lines.append('[2. JPEG Internal Structure]')
        lines.append(f'  Components        : {jpeg.get("num_components", "N/A")}')
        if jpeg.get('components'):
            for comp_name, comp_info in jpeg['components'].items():
                lines.append(f'    - {comp_name}: id={comp_info.get("id")}, '
                             f'sampling=H{comp_info.get("h_sampling")}V{comp_info.get("v_sampling")}, '
                             f'qt_table={comp_info.get("qt_table")}')

    qt = result.get('quantization', {})
    if qt:
        lines.append('')
        lines.append('[3. Quantization Tables]')
        for table_id, table_data in qt.items():
            lines.append(f'  Table {table_id}:')
            for row in table_data.get('rows', []):
                lines.append(f'    {row}')
            lines.append(f'    Average value: {table_data.get("average", "N/A")}')

    hf = result.get('huffman', {})
    if hf:
        lines.append('')
        lines.append('[4. Huffman Tables]')
        for key, info in hf.items():
            lines.append(f'  {key}: {info.get("num_codes", "N/A")} codes')

    apps = result.get('app_segments', {})
    if apps:
        lines.append('')
        lines.append('[5. Application Segments]')
        for marker, info in apps.items():
            lines.append(f'  {marker}: {info.get("description", "N/A")}')
            if info.get('details'):
                for d in info['details']:
                    lines.append(f'    - {d}')

    comments = result.get('comments', [])
    if comments:
        lines.append('')
        lines.append('[6. Comment Segments (COM)]')
        for c in comments:
            lines.append(f'  "{c}"')

    exif = result.get('exif', {})
    if exif.get('present'):
        lines.append('')
        lines.append('[7. EXIF Data]')
        if exif.get('camera'):
            lines.append('  Camera:')
            for k, v in exif['camera'].items():
                lines.append(f'    {k}: {v}')
        if exif.get('settings'):
            lines.append('  Settings:')
            for k, v in exif['settings'].items():
                lines.append(f'    {k}: {v}')
        if exif.get('gps'):
            lines.append('  GPS:')
            for k, v in exif['gps'].items():
                lines.append(f'    {k}: {v}')
        if exif.get('timestamps'):
            lines.append('  Timestamps:')
            for k, v in exif['timestamps'].items():
                lines.append(f'    {k}: {v}')
        if exif.get('software'):
            lines.append('  Software:')
            for k, v in exif['software'].items():
                lines.append(f'    {k}: {v}')
    elif exif.get('warnings'):
        lines.append('')
        lines.append('[7. EXIF Data]')
        for w in exif['warnings']:
            lines.append(f'  - {w}')

    inconsistencies = result.get('inconsistencies', [])
    if inconsistencies:
        lines.append('')
        lines.append('[8. Inconsistencies & Suspicious Signs]')
        for inc in inconsistencies:
            lines.append(f'  [!] {inc}')

    interpretation = result.get('interpretation', [])
    if interpretation:
        lines.append('')
        lines.append('[9. Interpretation]')
        for line in interpretation:
            lines.append(f'  {line}')

    recommendations = result.get('recommendations', [])
    if recommendations:
        lines.append('')
        lines.append('[10. Recommendations]')
        for rec in recommendations:
            lines.append(f'  > {rec}')

    suspicion = result.get('suspicion_level', 'low')
    lines.append('')
    lines.append(f'  Overall Suspicion Level: {suspicion.upper()}')
    lines.append('')
    lines.append('=' * 55)
    return '\n'.join(lines)


def _get_bits_per_pixel(img):
    mode_bpp = {'1': 1, 'L': 8, 'P': 8, 'RGB': 24, 'RGBA': 32,
                'CMYK': 32, 'YCbCr': 24, 'LAB': 24, 'HSV': 24,
                'I': 32, 'F': 32}
    return mode_bpp.get(img.mode, 'N/A')


def _parse_jpeg_structure(filepath, result):
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
    except Exception:
        return

    if len(data) < 2 or data[0:2] != b'\xff\xd8':
        return

    jpeg = {'num_components': 0, 'components': {}}
    pos = 2
    app_segments = {}
    comments = []
    qt_tables = {}
    hf_tables = {}

    while pos < len(data) - 1:
        if data[pos] != 0xFF:
            pos += 1
            continue

        marker = data[pos + 1]
        marker_hex = f'0x{marker:02X}'

        if marker == 0xD9:
            break

        if marker == 0xDA:
            sos_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            if not jpeg['num_components']:
                jpeg['num_components'] = data[pos + 4]
            pos += 2 + sos_len
            continue

        if marker == 0xC0 or marker == 0xC2:
            seg_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            if pos + 4 + seg_len <= len(data):
                precision = data[pos + 4]
                height = struct.unpack('>H', data[pos + 5:pos + 7])[0]
                width = struct.unpack('>H', data[pos + 7:pos + 9])[0]
                num_comp = data[pos + 9]
                jpeg['precision'] = precision
                jpeg['encoded_width'] = width
                jpeg['encoded_height'] = height
                jpeg['num_components'] = num_comp
                jpeg['progressive'] = (marker == 0xC2)
                jpeg['baseline'] = (marker == 0xC0)
                comp_names = {1: 'Y', 2: 'Cb', 3: 'Cr'}
                for i in range(num_comp):
                    c_offset = pos + 10 + i * 3
                    if c_offset + 2 >= len(data):
                        break
                    cid = data[c_offset]
                    hv = data[c_offset + 1]
                    qt = data[c_offset + 2]
                    name = comp_names.get(cid, f'Comp{cid}')
                    jpeg['components'][name] = {
                        'id': cid,
                        'h_sampling': (hv >> 4) & 0x0F,
                        'v_sampling': hv & 0x0F,
                        'qt_table': qt
                    }
            pos += 2 + seg_len
            continue

        if marker >= 0xDB and marker <= 0xDB:
            seg_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            qt_pos = pos + 4
            while qt_pos < pos + 2 + seg_len:
                if qt_pos >= len(data):
                    break
                info_byte = data[qt_pos]
                table_id = info_byte & 0x0F
                precision = 16 if (info_byte >> 4) else 8
                qt_pos += 1
                table_values = []
                if precision == 8:
                    table_values = list(data[qt_pos:qt_pos + 64])
                    qt_pos += 64
                else:
                    for _ in range(64):
                        if qt_pos + 1 < len(data):
                            table_values.append(struct.unpack('>H', data[qt_pos:qt_pos + 2])[0])
                            qt_pos += 2
                if table_values:
                    avg = sum(table_values) / len(table_values)
                    rows = []
                    for row_idx in range(8):
                        row = table_values[row_idx * 8:(row_idx + 1) * 8]
                        rows.append(' '.join(f'{v:3d}' for v in row))
                    qt_tables[f'QT_{table_id}'] = {
                        'precision': precision,
                        'average': round(avg, 1),
                        'rows': rows
                    }
            pos += 2 + seg_len
            continue

        if marker >= 0xC4 and marker <= 0xC4:
            seg_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            ht_pos = pos + 4
            while ht_pos < pos + 2 + seg_len:
                if ht_pos >= len(data):
                    break
                info_byte = data[ht_pos]
                table_class = 'DC' if (info_byte >> 4) == 0 else 'AC'
                table_id = info_byte & 0x0F
                ht_pos += 1
                if table_class == 'DC':
                    num_codes = sum(data[ht_pos:ht_pos + 16]) if ht_pos + 16 <= len(data) else 0
                    ht_pos += 16 + num_codes
                else:
                    num_codes = sum(data[ht_pos:ht_pos + 16]) if ht_pos + 16 <= len(data) else 0
                    ht_pos += 16 + num_codes
                hf_tables[f'{table_class}_{table_id}'] = {'num_codes': num_codes}
            pos += 2 + seg_len
            continue

        if marker >= 0xE0 and marker <= 0xEF:
            seg_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            app_num = marker - 0xE0
            marker_name = f'APP{app_num}'
            seg_data = data[pos + 4:pos + 2 + seg_len]
            info = {'size': seg_len - 2, 'description': '', 'details': []}

            if app_num == 0:
                if seg_data[:5] == b'JFIF\x00':
                    info['description'] = 'JFIF Thumbnail'
                    try:
                        ver_major = seg_data[5]
                        ver_minor = seg_data[6]
                        info['details'].append(f'Version: {ver_major}.{ver_minor}')
                        units = seg_data[7]
                        xdens = struct.unpack('>H', seg_data[8:10])[0]
                        ydens = struct.unpack('>H', seg_data[10:12])[0]
                        unit_str = {0: 'aspect ratio', 1: 'DPI', 2: 'DPCM'}.get(units, 'unknown')
                        info['details'].append(f'Density: {xdens}x{ydens} ({unit_str})')
                    except Exception:
                        pass
                else:
                    info['description'] = f'APP0 ({seg_data[:10].decode("ascii", errors="replace")})'

            elif app_num == 1:
                info['description'] = 'EXIF / XMP Data'
                info['details'].append(f'Size: {seg_len - 2} bytes')
                if seg_data[:6] == b'Exif\x00\x00':
                    info['details'].append('Contains: EXIF (TIFF header)')

            elif app_num == 2:
                info['description'] = 'ICC Color Profile'
                info['details'].append(f'Size: {seg_len - 2} bytes')

            elif app_num == 13:
                info['description'] = 'Photoshop IRB / IPTC'
                if b'Photoshop' in seg_data or b'8BIM' in seg_data:
                    info['details'].append('Contains: Photoshop IRB markers')
                    info['details'].append('Indicates image was processed by Adobe Photoshop')
                info['details'].append(f'Size: {seg_len - 2} bytes')

            else:
                info['description'] = f'APP{app_num} segment'

            app_segments[marker_name] = info
            pos += 2 + seg_len
            continue

        if marker == 0xFE:
            seg_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            comment_data = data[pos + 4:pos + 2 + seg_len]
            try:
                comment_text = comment_data.decode('utf-8', errors='replace').strip('\x00')
                if comment_text:
                    comments.append(comment_text)
            except Exception:
                pass
            pos += 2 + seg_len
            continue

        if marker >= 0xD0 and marker <= 0xD7:
            pos += 2
            continue

        try:
            seg_len = struct.unpack('>H', data[pos + 2:pos + 4])[0]
            pos += 2 + seg_len
        except Exception:
            pos += 2
            continue

    result['jpeg_structure'] = jpeg
    result['app_segments'] = app_segments
    result['comments'] = comments
    if qt_tables:
        result['quantization'] = qt_tables
    if hf_tables:
        result['huffman'] = hf_tables


def _estimate_jpeg_quality(filepath, result):
    qt = result.get('quantization', {})
    if not qt:
        return

    standard_tables = {
        50: [
            16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,
            14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,
            18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,
            49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99
        ]
    }

    table_key = list(qt.keys())[0]
    current_table = []
    for row in qt[table_key].get('rows', []):
        current_table.extend([int(v) for v in row.split()])

    if len(current_table) != 64:
        return

    std50 = standard_tables[50]

    ratios = []
    for i in range(64):
        if current_table[i] == 0:
            continue
        if std50[i] == 0:
            continue
        ratios.append(current_table[i] / std50[i])

    if not ratios:
        return

    avg_ratio = sum(ratios) / len(ratios)

    if avg_ratio <= 0.1:
        quality = 100
    elif avg_ratio >= 2.0:
        quality = 1
    else:
        quality = max(1, min(100, int(100 - (avg_ratio - 0.1) / 1.9 * 99)))

    result['file']['estimated_quality'] = quality


def _calculate_compression_ratio(result):
    f = result.get('file', {})
    width = f.get('width', 0)
    height = f.get('height', 0)
    bpp = f.get('bits_per_pixel', 24)
    size_bytes = f.get('size_bytes', 0)

    if width and height and size_bytes:
        raw_size = width * height * (bpp if isinstance(bpp, int) else 24) / 8
        if raw_size > 0:
            ratio = raw_size / size_bytes
            f['compression_ratio'] = round(ratio, 1)


def _extract_exif_data(img, result):
    exif_result = {'present': False, 'camera': {}, 'settings': {},
                   'gps': {}, 'software': {}, 'timestamps': {}, 'basic': {},
                   'warnings': []}

    try:
        exif_data = img._getexif()
    except Exception:
        exif_data = None

    if not exif_data:
        exif_result['warnings'].append('No EXIF data found in image')
        result['exif'] = exif_result
        return

    exif_result['present'] = True
    raw_gps = {}

    for tag_id, value in exif_data.items():
        tag_name = TAGS.get(tag_id, tag_id)

        if tag_name == 'GPSInfo':
            for gps_tag_id, gps_value in value.items():
                gps_tag_name = GPSTAGS.get(gps_tag_id, gps_tag_id)
                raw_gps[gps_tag_name] = gps_value
                exif_result['gps'][gps_tag_name] = str(gps_value)
            try:
                lat = _convert_gps_coord(raw_gps.get('GPSLatitude'), raw_gps.get('GPSLatitudeRef'))
                lon = _convert_gps_coord(raw_gps.get('GPSLongitude'), raw_gps.get('GPSLongitudeRef'))
                if lat is not None and lon is not None:
                    exif_result['gps']['decimal_latitude'] = round(lat, 6)
                    exif_result['gps']['decimal_longitude'] = round(lon, 6)
            except Exception:
                pass
            continue

        if tag_name in ('Make', 'Model', 'LensMake', 'LensModel'):
            exif_result['camera'][tag_name] = str(value)
        elif tag_name in ('ExposureTime', 'FNumber', 'ISOSpeedRatings',
                          'FocalLength', 'FocalLengthIn35mmFilm',
                          'WhiteBalance', 'Flash', 'MeteringMode',
                          'ExposureProgram', 'ExposureMode',
                          'MaxApertureValue', 'DigitalZoomRatio'):
            exif_result['settings'][tag_name] = _format_exif_value(tag_name, value)
        elif tag_name in ('DateTime', 'DateTimeOriginal', 'DateTimeDigitized',
                          'SubSecTime', 'SubSecTimeOriginal', 'SubSecTimeDigitized'):
            exif_result['timestamps'][tag_name] = str(value)
        elif tag_name in ('Software', 'ProcessingSoftware', 'HostComputer'):
            exif_result['software'][tag_name] = str(value)
        elif tag_name in ('ImageWidth', 'ImageLength', 'BitsPerSample',
                          'Compression', 'PhotometricInterpretation',
                          'Orientation', 'SamplesPerPixel'):
            exif_result['basic'][tag_name] = str(value)

    if not exif_result['camera']:
        exif_result['warnings'].append('No camera information found')
    if not exif_result['timestamps'].get('DateTimeOriginal'):
        exif_result['warnings'].append('Original capture timestamp missing')

    result['exif'] = exif_result


def _detect_inconsistencies(result):
    issues = []
    f = result.get('file', {})
    apps = result.get('app_segments', {})
    exif = result.get('exif', {})

    if 'APP13' in apps:
        details = apps['APP13'].get('details', [])
        for d in details:
            if 'Photoshop' in d:
                if 'Image processed by Adobe Photoshop' not in issues:
                    issues.append('Image processed by Adobe Photoshop (APP13 contains IRB markers)')
                break

    if 'APP2' in apps:
        desc = apps['APP2'].get('description', '')
        if 'ICC' in desc:
            issues.append('ICC color profile present - may indicate professional editing workflow')

    for marker, info in apps.items():
        size = info.get('size', 0)
        if size > 50000:
            issues.append(f'{marker} segment is unusually large ({_format_file_size(size)}) - may contain embedded data')

    if exif.get('software'):
        for key, val in exif['software'].items():
            if any(sw in val.lower() for sw in ['photoshop', 'gimp', 'paint.net', 'lightroom', 'snapseed']):
                issues.append(f'Editing software detected in EXIF: {key} = {val}')

    timestamps = exif.get('timestamps', {})
    if timestamps.get('DateTimeOriginal'):
        ts = timestamps['DateTimeOriginal']
        try:
            parts = ts.replace(':', ' ').split()
            year = int(parts[0])
            if year < 1990 or year > 2030:
                issues.append(f'Unusual capture date: {ts} (year {year} seems implausible)')
        except Exception:
            pass

    if timestamps.get('DateTime') and timestamps.get('DateTimeOriginal'):
        if timestamps['DateTime'] != timestamps['DateTimeOriginal']:
            issues.append('Modification date differs from capture date - image may have been edited')

    comments = result.get('comments', [])
    for c in comments:
        cl = c.lower()
        if any(w in cl for w in ['photoshop', 'gimp', 'edited', 'modified']):
            issues.append(f'Comment segment suggests editing: "{c}"')

    jfif_dpi = None
    app0 = apps.get('APP0', {})
    if 'JFIF' in app0.get('description', ''):
        for d in app0.get('details', []):
            if 'DPI' in d:
                try:
                    parts = d.split(':')[1].strip()
                    xdens = int(parts.split('x')[0])
                    jfif_dpi = xdens
                except Exception:
                    pass

    exif_dpi = None
    if f.get('dpi_x'):
        exif_dpi = f['dpi_x']

    if jfif_dpi and exif_dpi and abs(jfif_dpi - exif_dpi) > 1:
        issues.append(f'DPI mismatch: JFIF says {jfif_dpi}, EXIF says {exif_dpi}')

    has_jfif = 'APP0' in apps and 'JFIF' in apps['APP0'].get('description', '')
    has_exif = exif.get('present', False)

    if has_jfif and not has_exif:
        issues.append('JFIF header present but no EXIF - may indicate image was re-saved by a simple editor')

    has_photoshop = 'APP13' in apps
    has_xmp = any('XMP' in info.get('description', '') for info in apps.values())

    if has_photoshop and has_xmp and not has_exif:
        issues.append('Adobe markers present (APP13 + XMP) but original EXIF was stripped')

    qt = result.get('quantization', {})
    if qt:
        for tid, tdata in qt.items():
            avg = tdata.get('average', 0)
            if avg < 3:
                issues.append(f'Very low quantization values ({tid}, avg={avg}) - extremely high quality, unusual for consumer cameras')

    if has_exif and not exif.get('camera'):
        issues.append('EXIF present but no camera Make/Model - metadata may have been partially stripped')

    result['inconsistencies'] = issues


def _generate_interpretation(result):
    interpretation = []
    recommendations = []
    suspicion = 'low'

    exif = result.get('exif', {})
    issues = result.get('inconsistencies', [])
    apps = result.get('app_segments', {})
    f = result.get('file', {})
    has_exif = exif.get('present', False)

    if not has_exif:
        interpretation.append('This image contains NO EXIF metadata.')
        interpretation.append('')
        interpretation.append('Possible reasons:')
        interpretation.append('  1. Screenshot from a phone or computer')
        interpretation.append('  2. Downloaded from social media (Facebook, Twitter, Instagram strip EXIF)')
        interpretation.append('  3. Exported from an image editor without metadata')
        interpretation.append('  4. Created programmatically (e.g., generated image)')
        interpretation.append('  5. Intentionally stripped for privacy')
        interpretation.append('')
        interpretation.append('Lack of EXIF does NOT prove the image is manipulated,')
        interpretation.append('but it prevents verification of camera, location, and timestamp.')

        if apps.get('APP13'):
            interpretation.append('')
            interpretation.append('However, APP13 (Photoshop) markers are present,')
            interpretation.append('indicating the image was processed by editing software.')

        recommendations.append('Run ELA (Error Level Analysis) to check for re-compression artifacts')
        recommendations.append('Run Noise Analysis to check for inconsistent noise patterns')
        recommendations.append('Run Splicing Detection to compare pixel statistics across regions')
        recommendations.append('Check if the image is a known screenshot format (exact screen dimensions)')

        if 'APP13' in apps:
            suspicion = 'medium'
    else:
        interpretation.append('EXIF metadata found and extracted.')
        if not issues:
            interpretation.append('All metadata fields are consistent. No suspicious signs detected.')
        else:
            interpretation.append(f'{len(issues)} inconsistency/inconsistencies detected - review details above.')

        recommendations.append('Verify camera model matches known devices')
        if exif.get('gps'):
            recommendations.append('Cross-reference GPS coordinates with reported location')
        recommendations.append('Check timestamps for logical consistency')

    quality = f.get('estimated_quality')
    if quality:
        if quality < 30:
            interpretation.append(f'Very low JPEG quality ({quality}%) suggests aggressive compression.')
        elif quality > 95:
            interpretation.append(f'Very high JPEG quality ({quality}%) - raw or near-lossless compression.')

    suspicion_scores = {
        'no_exif_with_photoshop': 2,
        'metadata_stripped': 3,
        'editing_software_detected': 1,
        'unusual_date': 2,
        'dpi_mismatch': 1,
        'large_app_segment': 2,
        'date_mismatch': 1,
    }

    score = 0
    for issue in issues:
        issue_lower = issue.lower()
        if 'stripped' in issue_lower:
            score += suspicion_scores.get('metadata_stripped', 1)
        elif 'photoshop' in issue_lower or 'editing' in issue_lower:
            score += suspicion_scores.get('editing_software_detected', 1)
        elif 'unusual' in issue_lower or 'implausible' in issue_lower:
            score += suspicion_scores.get('unusual_date', 1)
        elif 'mismatch' in issue_lower:
            score += suspicion_scores.get('dpi_mismatch', 1)
        elif 'large' in issue_lower:
            score += suspicion_scores.get('large_app_segment', 1)
        elif 'differs' in issue_lower:
            score += suspicion_scores.get('date_mismatch', 1)

    if not has_exif and 'APP13' in apps:
        score += suspicion_scores.get('no_exif_with_photoshop', 1)

    if score >= 4:
        suspicion = 'high'
    elif score >= 2:
        suspicion = 'medium'

    result['interpretation'] = interpretation
    result['recommendations'] = recommendations
    result['suspicion_level'] = suspicion


def _format_exif_value(tag_name, value):
    if tag_name == 'ExposureTime':
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            if value[0] / value[1] < 1:
                return f'1/{int(value[1] / value[0])}s'
            return f'{value[0]}/{value[1]}s'
        return str(value)
    elif tag_name == 'FNumber':
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            return f'f/{value[0] / value[1]:.1f}'
        return str(value)
    elif tag_name == 'FocalLength':
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            return f'{value[0] / value[1]:.1f}mm'
        return str(value)
    elif tag_name == 'MaxApertureValue':
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            return f'f/{value[0] / value[1]:.1f}'
        return str(value)
    elif tag_name == 'ISOSpeedRatings':
        return f'ISO {value}'
    return str(value)


def _convert_gps_coord(coord, ref):
    if not coord or not ref:
        return None
    try:
        d, m, s = coord[0], coord[1], coord[2]
        if isinstance(d, tuple): d = d[0] / d[1]
        if isinstance(m, tuple): m = m[0] / m[1]
        if isinstance(s, tuple): s = s[0] / s[1]
        result = d + m / 60.0 + s / 3600.0
        if ref in (b'S', b'W', 'S', 'W'):
            result = -result
        return result
    except Exception:
        return None


def _format_file_size(size_bytes):
    if size_bytes < 1024:
        return f'{size_bytes} B'
    elif size_bytes < 1024 * 1024:
        return f'{size_bytes / 1024:.1f} KB'
    else:
        return f'{size_bytes / (1024 * 1024):.1f} MB'
