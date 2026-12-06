//! 4-tier runtime SIMD dispatch for dti-v:
//!   Tier 1: avx2 + fma + f16c
//!   Tier 2: sse3 + f16c
//!   Tier 3: sse3
//!   Tier 4: portable scalar (all architectures)
//!
//! Every SIMD kernel carries an exact scalar reference and parity tests.

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    Avx2FmaF16c,
    Sse3F16c,
    Sse3,
    Scalar,
}

impl SimdTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx2FmaF16c => "avx2+fma3+f16c",
            Self::Sse3F16c => "sse3+f16c",
            Self::Sse3 => "sse3",
            Self::Scalar => "scalar",
        }
    }

    pub fn from_env_override() -> Option<Self> {
        let val = std::env::var("DTI_SIMD").ok()?;
        match val.trim().to_ascii_lowercase().as_str() {
            "avx2" | "avx2+fma+f16c" | "avx2+fma3+f16c" => Some(Self::Avx2FmaF16c),
            "sse3_f16c" | "sse3+f16c" => Some(Self::Sse3F16c),
            "sse3" => Some(Self::Sse3),
            "scalar" => Some(Self::Scalar),
            _ => None,
        }
    }
}

/// Detect the highest supported SIMD tier on the host CPU (respecting safe `DTI_SIMD` downgrade).
pub fn detect_tier() -> SimdTier {
    static TIER: OnceLock<SimdTier> = OnceLock::new();
    *TIER.get_or_init(|| {
        let hw = detect_hw_tier();
        match SimdTier::from_env_override() {
            Some(req) if tier_supported(req, hw) => req,
            _ => hw,
        }
    })
}

fn tier_supported(req: SimdTier, hw: SimdTier) -> bool {
    matches!(
        (req, hw),
        (SimdTier::Scalar, _)
            | (
                SimdTier::Sse3,
                SimdTier::Sse3 | SimdTier::Sse3F16c | SimdTier::Avx2FmaF16c
            )
            | (SimdTier::Sse3F16c, SimdTier::Sse3F16c | SimdTier::Avx2FmaF16c)
            | (SimdTier::Avx2FmaF16c, SimdTier::Avx2FmaF16c)
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect_hw_tier() -> SimdTier {
    let has_sse3 = std::is_x86_feature_detected!("sse3");
    let has_f16c = std::is_x86_feature_detected!("f16c");
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    let has_fma = std::is_x86_feature_detected!("fma");

    if has_avx2 && has_fma && has_f16c {
        SimdTier::Avx2FmaF16c
    } else if has_sse3 && has_f16c {
        SimdTier::Sse3F16c
    } else if has_sse3 {
        SimdTier::Sse3
    } else {
        SimdTier::Scalar
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn detect_hw_tier() -> SimdTier {
    SimdTier::Scalar
}

/// Exact portable IEEE-754 binary16 -> binary32 scalar reference.
#[inline]
pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x001f) as u32;
    let mut mant = (h & 0x03ff) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127u32 - 14u32;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x03ff;
            sign | (e << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Unpack a slice of IEEE-754 F16 lanes to F32 using the active SIMD tier.
pub fn unpack_f16_to_f32(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        match detect_tier() {
            SimdTier::Avx2FmaF16c => {
                // SAFETY: detect_tier() verified AVX2+F16C.
                unsafe { unpack_f16_avx2(&src[..n], &mut dst[..n]) };
                return;
            }
            SimdTier::Sse3F16c => {
                // SAFETY: detect_tier() verified SSE3+F16C.
                unsafe { unpack_f16_sse3_f16c(&src[..n], &mut dst[..n]) };
                return;
            }
            SimdTier::Sse3 | SimdTier::Scalar => {}
        }
    }
    for i in 0..n {
        dst[i] = f16_to_f32_scalar(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn unpack_f16_avx2(src: &[u16], dst: &mut [f32]) {
    use core::arch::x86_64::{_mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128, __m128i};
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n == src.len() == dst.len().
        let h = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        let v = _mm256_cvtph_ps(h);
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(i), v) };
        i += 8;
    }
    while i < n {
        dst[i] = f16_to_f32_scalar(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3,f16c")]
unsafe fn unpack_f16_sse3_f16c(src: &[u16], dst: &mut [f32]) {
    use core::arch::x86_64::{
        _mm_cvtph_ps, _mm_loadu_si128, _mm_srli_si128, _mm_storeu_ps, __m128i,
    };
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n == src.len() == dst.len().
        let h = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        let v0 = _mm_cvtph_ps(h);
        let v1 = _mm_cvtph_ps(_mm_srli_si128(h, 8));
        unsafe {
            _mm_storeu_ps(dst.as_mut_ptr().add(i), v0);
            _mm_storeu_ps(dst.as_mut_ptr().add(i + 4), v1);
        }
        i += 8;
    }
    while i < n {
        dst[i] = f16_to_f32_scalar(src[i]);
        i += 1;
    }
}

/// Scalar 64-bit word-at-a-time Longest-Common-Prefix byte index.
#[cfg(test)]
pub fn lcp_bytes_scalar(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let wa = u64::from_le_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let wb = u64::from_le_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        let diff = wa ^ wb;
        if diff != 0 {
            return i + (diff.trailing_zeros() as usize >> 3);
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn lcp_bytes_avx2(a: &[u8], b: &[u8]) -> usize {
    use core::arch::x86_64::{_mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, __m256i};
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: i + 32 <= n <= a.len() and b.len().
        let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i) };
        let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32;
        if mask != 0xFFFF_FFFF {
            return i + (!mask).trailing_zeros() as usize;
        }
        i += 32;
    }
    i + lcp_bytes_scalar(&a[i..n], &b[i..n])
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "sse3")]
unsafe fn lcp_bytes_sse3(a: &[u8], b: &[u8]) -> usize {
    use core::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, __m128i};
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n <= a.len() and b.len().
        let va = unsafe { _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i) };
        let vb = unsafe { _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i) };
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u32;
        if mask != 0xFFFF {
            return i + ((!mask) & 0xFFFF).trailing_zeros() as usize;
        }
        i += 16;
    }
    i + lcp_bytes_scalar(&a[i..n], &b[i..n])
}

/// Dispatching Longest-Common-Prefix byte comparator for KV-cache prefix auditing.
#[cfg(test)]
pub fn lcp_bytes(a: &[u8], b: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        match detect_tier() {
            SimdTier::Avx2FmaF16c => {
                // SAFETY: detect_tier() verified AVX2 support.
                unsafe { lcp_bytes_avx2(a, b) }
            }
            SimdTier::Sse3F16c | SimdTier::Sse3 => {
                // SAFETY: detect_tier() verified SSE3 support.
                unsafe { lcp_bytes_sse3(a, b) }
            }
            SimdTier::Scalar => lcp_bytes_scalar(a, b),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        lcp_bytes_scalar(a, b)
    }
}

/// Longest-Common-Prefix over `u32` token-ID slices (AVX2 / SSE3 / scalar via byte LCP).
#[cfg(test)]
pub fn lcp_u32(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0;
    }
    // SAFETY: u32 slices are valid contiguous initialized bytes of length n * 4.
    let ba = unsafe { core::slice::from_raw_parts(a.as_ptr() as *const u8, n * 4) };
    let bb = unsafe { core::slice::from_raw_parts(b.as_ptr() as *const u8, n * 4) };
    lcp_bytes(ba, bb) >> 2
}

/// Scalar substring search reference.
pub fn find_sub_scalar(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    let first = needle[0];
    let last = needle[needle.len() - 1];
    let span = needle.len() - 1;
    let limit = hay.len() - needle.len();
    let mut i = 0usize;
    while i <= limit {
        if hay[i] == first && hay[i + span] == last && &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_sub_avx2(hay: &[u8], needle: &[u8]) -> Option<usize> {
    use core::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi8, __m256i,
    };
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    let span = needle.len() - 1;
    let v_first = _mm256_set1_epi8(needle[0] as i8);
    let v_last = _mm256_set1_epi8(needle[span] as i8);
    let mut i = 0usize;
    while i + span + 32 <= hay.len() {
        // SAFETY: i + span + 32 <= hay.len().
        let b_first = unsafe { _mm256_loadu_si256(hay.as_ptr().add(i) as *const __m256i) };
        let b_last = unsafe { _mm256_loadu_si256(hay.as_ptr().add(i + span) as *const __m256i) };
        let eq = _mm256_and_si256(
            _mm256_cmpeq_epi8(b_first, v_first),
            _mm256_cmpeq_epi8(b_last, v_last),
        );
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let pos = i + bit;
            if &hay[pos..pos + needle.len()] == needle {
                return Some(pos);
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    find_sub_scalar(&hay[i..], needle).map(|off| i + off)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3")]
unsafe fn find_sub_sse3(hay: &[u8], needle: &[u8]) -> Option<usize> {
    use core::arch::x86_64::{
        _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8, __m128i,
    };
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    let span = needle.len() - 1;
    let v_first = _mm_set1_epi8(needle[0] as i8);
    let v_last = _mm_set1_epi8(needle[span] as i8);
    let mut i = 0usize;
    while i + span + 16 <= hay.len() {
        // SAFETY: i + span + 16 <= hay.len().
        let b_first = unsafe { _mm_loadu_si128(hay.as_ptr().add(i) as *const __m128i) };
        let b_last = unsafe { _mm_loadu_si128(hay.as_ptr().add(i + span) as *const __m128i) };
        let eq = _mm_and_si128(
            _mm_cmpeq_epi8(b_first, v_first),
            _mm_cmpeq_epi8(b_last, v_last),
        );
        let mut mask = _mm_movemask_epi8(eq) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let pos = i + bit;
            if &hay[pos..pos + needle.len()] == needle {
                return Some(pos);
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    find_sub_scalar(&hay[i..], needle).map(|off| i + off)
}

/// SIMD-accelerated wire-signature needle search (first+last byte vectorized pre-filter).
pub fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        match detect_tier() {
            SimdTier::Avx2FmaF16c => {
                // SAFETY: detect_tier() verified AVX2.
                unsafe { find_sub_avx2(hay, needle) }
            }
            SimdTier::Sse3F16c | SimdTier::Sse3 => {
                // SAFETY: detect_tier() verified SSE3.
                unsafe { find_sub_sse3(hay, needle) }
            }
            SimdTier::Scalar => find_sub_scalar(hay, needle),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        find_sub_scalar(hay, needle)
    }
}

/// Portable scalar F16-to-F32 dot product reference.
pub fn dot_f16_f32_scalar(row_f16: &[u16], q_f32: &[f32]) -> f32 {
    let n = row_f16.len().min(q_f32.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        a0 += f16_to_f32_scalar(row_f16[i]) * q_f32[i];
        a1 += f16_to_f32_scalar(row_f16[i + 1]) * q_f32[i + 1];
        a2 += f16_to_f32_scalar(row_f16[i + 2]) * q_f32[i + 2];
        a3 += f16_to_f32_scalar(row_f16[i + 3]) * q_f32[i + 3];
        i += 4;
    }
    let mut sum = (a0 + a1) + (a2 + a3);
    while i < n {
        sum += f16_to_f32_scalar(row_f16[i]) * q_f32[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_f32_avx2_fma_f16c(row_f16: &[u16], q_f32: &[f32]) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtph_ps, _mm256_extractf128_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32,
        _mm_hadd_ps, _mm_loadu_si128, __m128i,
    };
    let n = row_f16.len().min(q_f32.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n <= row_f16.len() and q_f32.len().
        let h0 = unsafe { _mm_loadu_si128(row_f16.as_ptr().add(i) as *const __m128i) };
        let h1 = unsafe { _mm_loadu_si128(row_f16.as_ptr().add(i + 8) as *const __m128i) };
        let v0 = _mm256_cvtph_ps(h0);
        let v1 = _mm256_cvtph_ps(h1);
        let q0 = unsafe { _mm256_loadu_ps(q_f32.as_ptr().add(i)) };
        let q1 = unsafe { _mm256_loadu_ps(q_f32.as_ptr().add(i + 8)) };
        acc0 = _mm256_fmadd_ps(v0, q0, acc0);
        acc1 = _mm256_fmadd_ps(v1, q1, acc1);
        i += 16;
    }
    if i + 8 <= n {
        let h0 = unsafe { _mm_loadu_si128(row_f16.as_ptr().add(i) as *const __m128i) };
        let v0 = _mm256_cvtph_ps(h0);
        let q0 = unsafe { _mm256_loadu_ps(q_f32.as_ptr().add(i)) };
        acc0 = _mm256_fmadd_ps(v0, q0, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut sum = _mm_cvtss_f32(s);
    while i < n {
        sum += f16_to_f32_scalar(row_f16[i]) * q_f32[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3,f16c")]
unsafe fn dot_f16_f32_sse3_f16c(row_f16: &[u16], q_f32: &[f32]) -> f32 {
    use core::arch::x86_64::{
        _mm_add_ps, _mm_cvtph_ps, _mm_cvtss_f32, _mm_hadd_ps, _mm_loadu_ps, _mm_loadu_si128,
        _mm_mul_ps, _mm_setzero_ps, _mm_srli_si128, __m128i,
    };
    let n = row_f16.len().min(q_f32.len());
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n <= row_f16.len() and q_f32.len().
        let h = unsafe { _mm_loadu_si128(row_f16.as_ptr().add(i) as *const __m128i) };
        let v0 = _mm_cvtph_ps(h);
        let v1 = _mm_cvtph_ps(_mm_srli_si128(h, 8));
        let q0 = unsafe { _mm_loadu_ps(q_f32.as_ptr().add(i)) };
        let q1 = unsafe { _mm_loadu_ps(q_f32.as_ptr().add(i + 4)) };
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, q0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, q1));
        i += 8;
    }
    let s = _mm_add_ps(acc0, acc1);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut sum = _mm_cvtss_f32(s);
    while i < n {
        sum += f16_to_f32_scalar(row_f16[i]) * q_f32[i];
        i += 1;
    }
    sum
}

/// Dispatching F16-to-F32 dot product across all runtime tiers.
pub fn dot_f16_f32(row_f16: &[u16], q_f32: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        match detect_tier() {
            SimdTier::Avx2FmaF16c => {
                // SAFETY: detect_tier() verified AVX2+FMA+F16C.
                unsafe { dot_f16_f32_avx2_fma_f16c(row_f16, q_f32) }
            }
            SimdTier::Sse3F16c => {
                // SAFETY: detect_tier() verified SSE3+F16C.
                unsafe { dot_f16_f32_sse3_f16c(row_f16, q_f32) }
            }
            SimdTier::Sse3 | SimdTier::Scalar => dot_f16_f32_scalar(row_f16, q_f32),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        dot_f16_f32_scalar(row_f16, q_f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lcp_parity_across_tiers() {
        let mut a = vec![b'A'; 4099];
        let mut b = a.clone();
        assert_eq!(lcp_bytes(&a, &b), 4099);
        assert_eq!(lcp_bytes_scalar(&a, &b), 4099);

        for pos in [0usize, 1, 7, 8, 15, 16, 31, 32, 33, 1023, 1024, 4098] {
            b[pos] ^= 0x55;
            assert_eq!(lcp_bytes_scalar(&a, &b), pos);
            assert_eq!(lcp_bytes(&a, &b), pos);
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { lcp_bytes_avx2(&a, &b) }, pos);
                }
                if std::is_x86_feature_detected!("sse3") {
                    assert_eq!(unsafe { lcp_bytes_sse3(&a, &b) }, pos);
                }
            }
            b[pos] = a[pos];
        }
        a.clear();
        assert_eq!(lcp_bytes(&a, &b), 0);
    }

    #[test]
    fn find_sub_parity_across_tiers() {
        let needle = b"kv-cache=\"append-only-delta\"";
        let mut hay = vec![b'.'; 512];
        assert_eq!(find_sub(&hay, needle), None);
        for pos in [0usize, 1, 15, 16, 31, 32, 63, 255, 512 - needle.len()] {
            hay[pos..pos + needle.len()].copy_from_slice(needle);
            assert_eq!(find_sub_scalar(&hay, needle), Some(pos));
            assert_eq!(find_sub(&hay, needle), Some(pos));
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { find_sub_avx2(&hay, needle) }, Some(pos));
                }
                if std::is_x86_feature_detected!("sse3") {
                    assert_eq!(unsafe { find_sub_sse3(&hay, needle) }, Some(pos));
                }
            }
            hay[pos..pos + needle.len()].fill(b'.');
        }
    }

    #[test]
    fn lcp_u32_and_unpack_f16_parity() {
        let a = [11u32, 22, 33, 44, 55, 66, 77, 88, 99];
        let mut b = a;
        assert_eq!(lcp_u32(&a, &b), a.len());
        b[5] = 999;
        assert_eq!(lcp_u32(&a, &b), 5);

        // Exhaustive all 65,536 F16 bit patterns parity against F16C unpack
        let all_h: Vec<u16> = (0u32..=65535u32).map(|x| x as u16).collect();
        let mut out = vec![0.0f32; 65536];
        unpack_f16_to_f32(&all_h, &mut out);
        for (i, &h) in all_h.iter().enumerate() {
            let s = f16_to_f32_scalar(h);
            if s.is_nan() {
                assert!(out[i].is_nan(), "F16 NaN mismatch at 0x{h:04x}");
            } else {
                assert_eq!(s.to_bits(), out[i].to_bits(), "F16 bit mismatch at 0x{h:04x}");
            }
        }
    }

    #[test]
    fn dot_f16_parity_across_tiers() {
        let mut h = Vec::with_capacity(128);
        let mut q = Vec::with_capacity(128);
        for i in 0..128usize {
            let sign = if i % 3 == 0 { 0x8000u16 } else { 0u16 };
            let exp = ((12 + (i % 6)) as u16) << 10;
            let mant = ((i * 7) & 0x03ff) as u16;
            h.push(sign | exp | mant);
            q.push(((i as f32) - 64.0) * 0.015625);
        }
        let s = dot_f16_f32_scalar(&h, &q);
        let d = dot_f16_f32(&h, &q);
        assert!((s - d).abs() < 1e-4, "scalar={s} dispatched={d}");
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                let a = unsafe { dot_f16_f32_avx2_fma_f16c(&h, &q) };
                assert!((s - a).abs() < 1e-4, "scalar={s} avx2={a}");
            }
            if std::is_x86_feature_detected!("sse3") && std::is_x86_feature_detected!("f16c") {
                let e = unsafe { dot_f16_f32_sse3_f16c(&h, &q) };
                assert!((s - e).abs() < 1e-4, "scalar={s} sse3_f16c={e}");
            }
        }
    }
}
