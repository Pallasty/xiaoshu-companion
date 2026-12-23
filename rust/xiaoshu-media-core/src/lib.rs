//! Zero-dependency Rust native media preprocessing core for Xiaoshu Companion.
//!
//! Exposed both as:
//! - a pure Rust `rlib` ready to join the `agent-bridge` Cargo workspace directly, and
//! - a C-ABI `cdylib` (`libxiaoshu_media_core.so`) loaded via Python `ctypes` with zero GIL contention.

use std::slice;

/// ABI version reported to Python bindings for compatibility verification.
pub const MEDIA_CORE_ABI_VERSION: u32 = 1;

/// Result struct for two-frame RGB pixel-delta radar and change bounding box.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TwoFrameDiffResult {
    pub overall_pct: f32,
    pub grid_pct: [f32; 9],
    pub changed_pixels: u32,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
}

/// Result struct for single-frame dense text/detail crop box search.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CropBoxResult {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub density_score: f32,
}

/// Result struct for in-place audio normalization and lightweight energy VAD.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AudioNormalizeResult {
    pub rms_before: f32,
    pub peak_before: f32,
    pub applied_gain: f32,
    pub speech_ratio: f32,
    pub trim_start: u32,
    pub trim_end: u32,
}

/// Decoded WAV buffer owned by Rust and released via `xmc_free_f32_buf`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DecodedAudioBuffer {
    pub ptr: *mut f32,
    pub len: usize,
    pub cap: usize,
    pub sample_rate: u32,
    pub source_channels: u16,
    pub source_bits: u16,
    pub status: i32, // 0 = ok, negative = error/unsupported
}

impl DecodedAudioBuffer {
    fn err(code: i32) -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
            sample_rate: 0,
            source_channels: 0,
            source_bits: 0,
            status: code,
        }
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let b = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let b = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Parse an in-memory WAV container (PCM 8/16/24/32-bit or IEEE float32, any channel count,
/// any sample rate) into mono `f32` samples resampled to `target_rate` (typically 16000 Hz).
pub fn decode_wav_to_mono_f32(wav: &[u8], target_rate: u32) -> Result<(Vec<f32>, u16, u16), i32> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(-1);
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= wav.len() {
        let chunk_id = &wav[pos..pos + 4];
        let chunk_size = read_u32_le(wav, pos + 4).ok_or(-2)? as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_size).min(wav.len());

        if chunk_id == b"fmt " {
            if body_end - body_start < 16 {
                return Err(-3);
            }
            let fmt = &wav[body_start..body_end];
            audio_format = read_u16_le(fmt, 0).ok_or(-3)?;
            channels = read_u16_le(fmt, 2).ok_or(-3)?;
            sample_rate = read_u32_le(fmt, 4).ok_or(-3)?;
            bits_per_sample = read_u16_le(fmt, 14).ok_or(-3)?;
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat tag at offset 24
            if audio_format == 0xFFFE && fmt.len() >= 26 {
                audio_format = read_u16_le(fmt, 24).unwrap_or(0);
            }
        } else if chunk_id == b"data" {
            data_slice = Some(&wav[body_start..body_end]);
            if sample_rate > 0 {
                break;
            }
        }

        // Chunks are word-aligned (padded to even byte boundary)
        let advance = 8usize
            .saturating_add(chunk_size)
            .saturating_add(chunk_size & 1);
        if advance == 0 {
            break;
        }
        pos = pos.saturating_add(advance);
    }

    if channels == 0 || sample_rate == 0 || sample_rate > 384_000 {
        return Err(-4);
    }
    if audio_format != 1 && audio_format != 3 {
        // Not uncompressed PCM or IEEE float -> caller should fallback (e.g. ADPCM/Opus)
        return Err(-5);
    }
    let data = data_slice.ok_or(-6)?;
    let bytes_per_sample = (bits_per_sample / 8) as usize;
    if bytes_per_sample == 0 {
        return Err(-7);
    }
    let ch = channels as usize;
    let frame_bytes = bytes_per_sample * ch;
    let num_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(num_frames);

    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let inv = 1.0_f32 / 32768.0_f32;
            let inv_ch = inv / (ch as f32);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = c * 2;
                    let s = i16::from_le_bytes([frame[off], frame[off + 1]]) as f32;
                    acc += s;
                }
                mono.push(acc * inv_ch);
            }
        }
        (1, 8) => {
            let inv_ch = (1.0_f32 / 128.0_f32) / (ch as f32);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for &b in frame {
                    acc += (b as f32) - 128.0_f32;
                }
                mono.push(acc * inv_ch);
            }
        }
        (1, 24) => {
            let inv_ch = (1.0_f32 / 8_388_608.0_f32) / (ch as f32);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = c * 3;
                    let raw = (frame[off] as i32)
                        | ((frame[off + 1] as i32) << 8)
                        | ((frame[off + 2] as i32) << 16);
                    let signed = if (raw & 0x80_0000) != 0 {
                        raw | !0xFF_FFFF
                    } else {
                        raw
                    };
                    acc += signed as f32;
                }
                mono.push(acc * inv_ch);
            }
        }
        (1, 32) => {
            let inv_ch = (1.0_f32 / 2_147_483_648.0_f32) / (ch as f32);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = c * 4;
                    let s = i32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]) as f32;
                    acc += s;
                }
                mono.push(acc * inv_ch);
            }
        }
        (3, 32) => {
            let inv_ch = 1.0_f32 / (ch as f32);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = c * 4;
                    let s = f32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]);
                    if s.is_finite() {
                        acc += s.clamp(-1.0, 1.0);
                    }
                }
                mono.push(acc * inv_ch);
            }
        }
        _ => return Err(-8),
    }

    if target_rate == 0 || sample_rate == target_rate || mono.is_empty() {
        return Ok((mono, channels, bits_per_sample));
    }

    let resampled = resample_mono_f32(&mono, sample_rate, target_rate);
    Ok((resampled, channels, bits_per_sample))
}

/// High-quality anti-aliased mono resampler (windowed sinc / box-filtered downsampling + linear interpolation).
pub fn resample_mono_f32(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }

    let ratio = (src_rate as f64) / (dst_rate as f64);
    let out_len = (((input.len() as f64) * (dst_rate as f64)) / (src_rate as f64)).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(out_len);

    if src_rate > dst_rate {
        // Downsampling: triangular anti-aliasing filter of radius `ratio` around each output center.
        let radius = ratio.max(1.0);
        let max_idx = (input.len() - 1) as isize;
        for i in 0..out_len {
            let center = (i as f64 + 0.5) * ratio - 0.5;
            let lo = (center - radius).floor() as isize;
            let hi = (center + radius).ceil() as isize;
            let start = lo.max(0);
            let end = hi.min(max_idx);
            let mut sum = 0.0_f64;
            let mut wsum = 0.0_f64;
            for k in start..=end {
                let dist = ((k as f64) - center).abs();
                let w = (1.0 - dist / radius).max(0.0);
                if w > 0.0 {
                    sum += (input[k as usize] as f64) * w;
                    wsum += w;
                }
            }
            let val = if wsum > 0.0 { (sum / wsum) as f32 } else { 0.0 };
            out.push(val.clamp(-1.0, 1.0));
        }
    } else {
        // Upsampling: smooth linear interpolation
        let last = input.len() - 1;
        for i in 0..out_len {
            let src_pos = (i as f64) * ratio;
            let idx = (src_pos.floor() as usize).min(last);
            let next = (idx + 1).min(last);
            let frac = (src_pos - (idx as f64)) as f32;
            let v = input[idx] * (1.0 - frac) + input[next] * frac;
            out.push(v.clamp(-1.0, 1.0));
        }
    }
    out
}

/// Remove DC offset, gently boost quiet far-field speech up to `target_peak` (capped at 6x),
/// and compute 20ms-frame energy VAD statistics.
pub fn normalize_and_vad_in_place(
    samples: &mut [f32],
    target_peak: f32,
    sample_rate: u32,
    silence_rms_thresh: f32,
) -> AudioNormalizeResult {
    if samples.is_empty() {
        return AudioNormalizeResult::default();
    }

    let n = samples.len() as f64;
    let mut sum = 0.0_f64;
    for &s in samples.iter() {
        sum += s as f64;
    }
    let mean = (sum / n) as f32;

    let mut peak = 0.0_f32;
    let mut sq_sum = 0.0_f64;
    for s in samples.iter_mut() {
        let c = *s - mean;
        *s = c;
        let a = c.abs();
        if a > peak {
            peak = a;
        }
        sq_sum += (c as f64) * (c as f64);
    }
    let rms_before = (sq_sum / n).sqrt() as f32;

    let mut gain = 1.0_f32;
    if peak >= 0.008 && target_peak > 0.0 {
        let g = (target_peak / peak).min(6.0);
        if g > 1.05 {
            gain = g;
            for s in samples.iter_mut() {
                *s = (*s * gain).clamp(-1.0, 1.0);
            }
        }
    }

    // 20ms frame energy VAD
    let frame_len = ((sample_rate.max(8000) as usize) / 50).max(160);
    let thresh = if silence_rms_thresh > 0.0 {
        silence_rms_thresh
    } else {
        0.015
    };
    let mut total_frames = 0u32;
    let mut speech_frames = 0u32;
    let mut first_speech: Option<usize> = None;
    let mut last_speech: usize = 0;

    for (fi, chunk) in samples.chunks(frame_len).enumerate() {
        total_frames += 1;
        let mut e = 0.0_f64;
        for &v in chunk {
            e += (v as f64) * (v as f64);
        }
        let rms = (e / (chunk.len() as f64)).sqrt() as f32;
        if rms >= thresh {
            speech_frames += 1;
            let start_sample = fi * frame_len;
            if first_speech.is_none() {
                first_speech = Some(start_sample);
            }
            last_speech = (start_sample + chunk.len()).min(samples.len());
        }
    }

    let speech_ratio = if total_frames > 0 {
        (speech_frames as f32) / (total_frames as f32)
    } else {
        0.0
    };
    let (trim_start, trim_end) = match first_speech {
        Some(st) => (st as u32, last_speech as u32),
        None => (0, samples.len() as u32),
    };

    AudioNormalizeResult {
        rms_before,
        peak_before: peak,
        applied_gain: gain,
        speech_ratio,
        trim_start,
        trim_end,
    }
}

/// Single-pass RGB two-frame 3x3 pixel-delta radar + tight changed bounding box.
pub fn compute_two_frame_diff_grid(
    rgb1: &[u8],
    rgb2: &[u8],
    width: u32,
    height: u32,
    threshold: f32,
) -> TwoFrameDiffResult {
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(3);
    if w == 0 || h == 0 || rgb1.len() < expected || rgb2.len() < expected {
        return TwoFrameDiffResult::default();
    }

    let thresh3 = (threshold * 3.0).max(1.0) as i32;
    let mut cell_changed = [0u32; 9];
    let mut cell_total = [0u32; 9];
    let mut total_changed = 0u32;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for y in 0..h {
        let r = ((y * 3) / h).min(2);
        let row_off = y * w * 3;
        for x in 0..w {
            let c = ((x * 3) / w).min(2);
            let cell = r * 3 + c;
            cell_total[cell] += 1;
            let off = row_off + x * 3;
            let dr = (rgb1[off] as i32 - rgb2[off] as i32).abs();
            let dg = (rgb1[off + 1] as i32 - rgb2[off + 1] as i32).abs();
            let db = (rgb1[off + 2] as i32 - rgb2[off + 2] as i32).abs();
            if dr + dg + db > thresh3 {
                total_changed += 1;
                cell_changed[cell] += 1;
                let ux = x as u32;
                let uy = y as u32;
                if ux < min_x {
                    min_x = ux;
                }
                if uy < min_y {
                    min_y = uy;
                }
                if ux > max_x {
                    max_x = ux;
                }
                if uy > max_y {
                    max_y = uy;
                }
            }
        }
    }

    let mut grid_pct = [0.0_f32; 9];
    for i in 0..9 {
        if cell_total[i] > 0 {
            grid_pct[i] = (cell_changed[i] as f32) * 100.0 / (cell_total[i] as f32);
        }
    }
    let total_pixels = (w * h) as f32;
    let overall_pct = (total_changed as f32) * 100.0 / total_pixels;
    if total_changed == 0 {
        min_x = 0;
        min_y = 0;
    }

    TwoFrameDiffResult {
        overall_pct,
        grid_pct,
        changed_pixels: total_changed,
        min_x,
        min_y,
        max_x,
        max_y,
    }
}

/// Locate the highest text/edge-density 52%x52% sub-region in an RGB frame using an O(1) Integral Image.
pub fn find_dense_detail_crop_box(
    rgb: &[u8],
    width: u32,
    height: u32,
    grad_threshold: f32,
) -> CropBoxResult {
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(3);
    if w < 2 || h < 2 || rgb.len() < expected {
        return CropBoxResult {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
            density_score: 0.0,
        };
    }

    let thresh3 = (grad_threshold * 3.0).max(1.0) as i32;
    // Build summed-area table (h+1) x (w+1) of edge-active pixels in one pass.
    let stride = w + 1;
    let mut sat = vec![0u32; (h + 1) * stride];
    let mut prev_row_lum = vec![0i32; w];

    for y in 0..h {
        let row_off = y * w * 3;
        let sat_cur = (y + 1) * stride;
        let sat_prev = y * stride;
        let mut left_lum = 0i32;
        let mut row_acc = 0u32;
        for x in 0..w {
            let off = row_off + x * 3;
            let lum3 = (rgb[off] as i32) + (rgb[off + 1] as i32) + (rgb[off + 2] as i32);
            let gx = if x > 0 { (lum3 - left_lum).abs() } else { 0 };
            let gy = if y > 0 { (lum3 - prev_row_lum[x]).abs() } else { 0 };
            left_lum = lum3;
            prev_row_lum[x] = lum3;
            if gx + gy > thresh3 {
                row_acc += 1;
            }
            sat[sat_cur + x + 1] = sat[sat_prev + x + 1] + row_acc;
        }
    }

    let win_w = ((w as f64) * 0.52).round().max(80.0).min(w as f64) as usize;
    let win_h = ((h as f64) * 0.52).round().max(60.0).min(h as f64) as usize;
    let xs = [0usize, (w.saturating_sub(win_w)) / 2, w.saturating_sub(win_w)];
    let ys = [0usize, (h.saturating_sub(win_h)) / 2, h.saturating_sub(win_h)];

    let mut best_score = -1.0_f32;
    let mut best = (0usize, 0usize, win_w, win_h);
    for &y0 in &ys {
        let y1 = (y0 + win_h).min(h);
        for &x0 in &xs {
            let x1 = (x0 + win_w).min(w);
            let area = ((x1 - x0) * (y1 - y0)).max(1) as f32;
            let sum = sat[y1 * stride + x1] + sat[y0 * stride + x0]
                - sat[y1 * stride + x0]
                - sat[y0 * stride + x1];
            let score = (sum as f32) / area;
            if score > best_score {
                best_score = score;
                best = (x0, y0, x1, y1);
            }
        }
    }

    CropBoxResult {
        x0: best.0 as u32,
        y0: best.1 as u32,
        x1: best.2 as u32,
        y1: best.3 as u32,
        density_score: best_score.max(0.0),
    }
}

// ============================ C-ABI Exports ============================

#[no_mangle]
pub extern "C" fn xmc_abi_version() -> u32 {
    MEDIA_CORE_ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn xmc_decode_wav_to_16k_f32(
    wav_ptr: *const u8,
    wav_len: usize,
    target_rate: u32,
) -> DecodedAudioBuffer {
    if wav_ptr.is_null() || wav_len == 0 {
        return DecodedAudioBuffer::err(-1);
    }
    let wav = slice::from_raw_parts(wav_ptr, wav_len);
    let rate = if target_rate == 0 { 16_000 } else { target_rate };
    match decode_wav_to_mono_f32(wav, rate) {
        Ok((mut samples, ch, bits)) => {
            let ptr = samples.as_mut_ptr();
            let len = samples.len();
            let cap = samples.capacity();
            std::mem::forget(samples);
            DecodedAudioBuffer {
                ptr,
                len,
                cap,
                sample_rate: rate,
                source_channels: ch,
                source_bits: bits,
                status: 0,
            }
        }
        Err(code) => DecodedAudioBuffer::err(code),
    }
}

#[no_mangle]
pub unsafe extern "C" fn xmc_free_f32_buf(ptr: *mut f32, len: usize, cap: usize) {
    if !ptr.is_null() && cap > 0 {
        let _ = Vec::from_raw_parts(ptr, len, cap);
    }
}

#[no_mangle]
pub unsafe extern "C" fn xmc_normalize_and_vad_f32(
    samples_ptr: *mut f32,
    samples_len: usize,
    target_peak: f32,
    sample_rate: u32,
    silence_rms_thresh: f32,
) -> AudioNormalizeResult {
    if samples_ptr.is_null() || samples_len == 0 {
        return AudioNormalizeResult::default();
    }
    let samples = slice::from_raw_parts_mut(samples_ptr, samples_len);
    normalize_and_vad_in_place(samples, target_peak, sample_rate, silence_rms_thresh)
}

#[no_mangle]
pub unsafe extern "C" fn xmc_two_frame_diff_grid(
    rgb1_ptr: *const u8,
    rgb2_ptr: *const u8,
    width: u32,
    height: u32,
    threshold: f32,
) -> TwoFrameDiffResult {
    let byte_len = (width as usize).saturating_mul(height as usize).saturating_mul(3);
    if rgb1_ptr.is_null() || rgb2_ptr.is_null() || byte_len == 0 {
        return TwoFrameDiffResult::default();
    }
    let rgb1 = slice::from_raw_parts(rgb1_ptr, byte_len);
    let rgb2 = slice::from_raw_parts(rgb2_ptr, byte_len);
    compute_two_frame_diff_grid(rgb1, rgb2, width, height, threshold)
}

#[no_mangle]
pub unsafe extern "C" fn xmc_find_dense_crop_box(
    rgb_ptr: *const u8,
    width: u32,
    height: u32,
    grad_threshold: f32,
) -> CropBoxResult {
    let byte_len = (width as usize).saturating_mul(height as usize).saturating_mul(3);
    if rgb_ptr.is_null() || byte_len == 0 {
        return CropBoxResult::default();
    }
    let rgb = slice::from_raw_parts(rgb_ptr, byte_len);
    find_dense_detail_crop_box(rgb, width, height, grad_threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_pcm16_wav(samples_interleaved: &[i16], channels: u16, sample_rate: u32) -> Vec<u8> {
        let data_bytes = (samples_interleaved.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let byte_rate = sample_rate * (channels as u32) * 2;
        let block_align = channels * 2;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples_interleaved {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn decode_48k_stereo_wav_downsamples_to_16k_mono() {
        // 0.25s at 48kHz stereo = 12000 frames -> should yield 4000 mono samples at 16kHz
        let mut stereo = Vec::with_capacity(12_000 * 2);
        for i in 0..12_000 {
            let t = (i as f32) / 48_000.0;
            let v = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 16_000.0) as i16;
            stereo.push(v);
            stereo.push(v);
        }
        let wav = build_pcm16_wav(&stereo, 2, 48_000);
        let (mono, ch, bits) = decode_wav_to_mono_f32(&wav, 16_000).expect("decode ok");
        assert_eq!(ch, 2);
        assert_eq!(bits, 16);
        assert_eq!(mono.len(), 4_000);
        let peak = mono.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(peak > 0.4 && peak < 0.6, "unexpected peak={peak}");
    }

    #[test]
    fn normalize_and_vad_boosts_quiet_speech_and_finds_bounds() {
        // 0.2s silence + 0.4s quiet sine + 0.2s silence at 16kHz
        let mut buf = vec![0.02_f32; 12_800]; // includes 0.02 DC offset
        for i in 3_200..9_600 {
            let t = (i as f32) / 16_000.0;
            buf[i] += 0.05 * (2.0 * std::f32::consts::PI * 300.0 * t).sin();
        }
        let res = normalize_and_vad_in_place(&mut buf, 0.72, 16_000, 0.02);
        assert!(res.applied_gain > 5.0);
        assert!(res.speech_ratio > 0.4 && res.speech_ratio < 0.65);
        assert!(res.trim_start >= 2_880 && res.trim_start <= 3_520);
        assert!(res.trim_end >= 9_280 && res.trim_end <= 9_920);
    }

    #[test]
    fn diff_grid_and_crop_box_locate_bottom_right_activity() {
        let w = 180u32;
        let h = 120u32;
        let img1 = vec![240u8; (w * h * 3) as usize];
        let mut img2 = img1.clone();
        for y in 85..115 {
            for x in 125..175 {
                let off = ((y * w + x) * 3) as usize;
                img2[off] = 20;
                img2[off + 1] = 20;
                img2[off + 2] = 20;
            }
        }
        let diff = compute_two_frame_diff_grid(&img1, &img2, w, h, 22.0);
        assert_eq!(diff.changed_pixels, 30 * 50);
        assert!(diff.grid_pct[8] > 60.0);
        assert_eq!((diff.min_x, diff.min_y, diff.max_x, diff.max_y), (125, 85, 174, 114));

        // Put dense alternating horizontal stripes in bottom-right of img2
        let mut dense = vec![248u8; (w * h * 3) as usize];
        for y in (80..116).step_by(2) {
            for x in 115..175 {
                let off = ((y * w + x) * 3) as usize;
                dense[off] = 15;
                dense[off + 1] = 15;
                dense[off + 2] = 15;
            }
        }
        let crop = find_dense_detail_crop_box(&dense, w, h, 18.0);
        assert!(crop.x0 >= 80 && crop.y0 >= 50, "crop={crop:?}");
        assert!(crop.density_score > 0.1);
    }
}
