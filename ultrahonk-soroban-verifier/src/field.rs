use soroban_sdk::{crypto::bn254::Bn254Fr as Fr, BytesN, Env, U256};

#[cfg(not(feature = "std"))]
use alloc::{borrow::ToOwned, string::String};

#[inline(always)]
fn normalize_hex(s: &str) -> String {
    let raw = s.trim_start_matches("0x");
    if raw.len() & 1 == 1 {
        let mut out = String::with_capacity(raw.len() + 1);
        out.push('0');
        out.push_str(raw);
        out
    } else {
        raw.to_owned()
    }
}

/// Construct Fr zero.
#[inline(always)]
pub fn fr_zero(env: &Env) -> Fr {
    U256::from_u32(env, 0).into()
}

/// Construct Fr one.
#[inline(always)]
pub fn fr_one(env: &Env) -> Fr {
    U256::from_u32(env, 1).into()
}

/// Construct Fr from u64.
#[inline(always)]
pub fn fr_from_u64(env: &Env, x: u64) -> Fr {
    let lo = x as u32;
    let hi = (x >> 32) as u32;
    if hi == 0 {
        U256::from_u32(env, lo).into()
    } else {
        U256::from_parts(env, 0, 0, 0, x).into()
    }
}

/// Construct from hex string (with or without 0x prefix).
pub fn fr_from_str(env: &Env, s: &str) -> Fr {
    let bytes = hex::decode(normalize_hex(s)).expect("hex decode failed");
    assert!(bytes.len() <= 32, "hex input exceeds 32 bytes");
    let mut padded = [0u8; 32];
    let offset = 32 - bytes.len();
    padded[offset..].copy_from_slice(&bytes);
    fr_from_bytes(env, &padded)
}

/// Construct from a 32-byte big-endian array.
#[inline(always)]
pub fn fr_from_bytes(env: &Env, bytes: &[u8; 32]) -> Fr {
    Fr::from_bytes(BytesN::from_array(env, bytes))
}

/// Convert Fr to 32-byte big-endian representation.
#[inline(always)]
pub fn fr_to_bytes(fr: &Fr) -> [u8; 32] {
    fr.to_bytes().to_array()
}

/// Negate an Fr element.
#[inline(always)]
pub fn fr_neg(fr: Fr) -> Fr {
    let env = fr.env().clone();
    fr_zero(&env) - fr
}

/// Check if Fr is zero.
#[inline(always)]
pub fn fr_is_zero(fr: &Fr) -> bool {
    *fr == fr_zero(fr.env())
}

/// Fr exponentiation with u64 exponent (convenience wrapper).
#[inline(always)]
pub fn fr_pow(fr: &Fr, exp: u64) -> Fr {
    fr.pow(exp)
}

/// Montgomery batch inversion: compute all inverses of `vals[..n]` using a
/// single field inversion + 3*(n-1) multiplications, writing results into `out`.
/// Both `vals` and `out` must have the same length.
/// Returns an error if any element is zero (the product is non-invertible).
pub fn batch_inverse(vals: &[Fr], out: &mut [Fr]) -> Result<(), &'static str> {
    let n = vals.len();
    assert_eq!(n, out.len(), "batch_inverse: len mismatch");

    if n == 0 {
        return Ok(());
    }

    // 1) Build prefix products in `out`: out[i] = vals[0] * vals[1] * ... * vals[i]
    out[0] = vals[0].clone();
    for i in 1..n {
        out[i] = out[i - 1].clone() * vals[i].clone();
    }

    // 2) Invert the total product
    let total = out[n - 1].clone();
    if fr_is_zero(&total) {
        return Err("batch_inverse: product is zero (at least one input element is zero)");
    }
    let mut inv_acc = total.inv();

    // 3) Sweep back to recover individual inverses
    for i in (1..n).rev() {
        out[i] = inv_acc.clone() * out[i - 1].clone();
        inv_acc = inv_acc * vals[i].clone();
    }
    out[0] = inv_acc;
    Ok(())
}
