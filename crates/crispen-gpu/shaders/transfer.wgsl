// Transfer functions. Mirrors crispen-core/src/color/transfer.rs. Shared with
// programs that show pictures, so that it can stand alone.

struct Tf { kind: u32, a: vec4<f32>, b: vec4<f32> }

// pow() that is defined at zero on every driver.
fn powr(x: vec3<f32>, y: f32) -> vec3<f32> {
    return select(vec3<f32>(0.0), pow(max(x, vec3<f32>(1e-30)), vec3<f32>(y)), x > vec3<f32>(0.0));
}
fn cbrt3(x: vec3<f32>) -> vec3<f32> { return sign(x) * powr(abs(x), 1.0 / 3.0); }

const PQ_M1: f32 = 0.15930176;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;
const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.5599107;
const HLG_PEAK: f32 = 10.0;
const LUMA_2020 = vec3<f32>(0.2627, 0.6780, 0.0593);
const APPLE_R0: f32 = -0.05641088;
const APPLE_C: f32 = 47.28711;
const APPLE_BETA: f32 = 0.00964052;
const APPLE_GAMMA: f32 = 0.08550479;
const APPLE_DELTA: f32 = 0.69336945;
const APPLE_RT: f32 = 0.01;

fn decode(t: Tf, v: vec3<f32>) -> vec3<f32> {
    let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), v < vec3<f32>(0.0));
    let m = abs(v);
    switch t.kind {
        case 1u: { return s * powr(m, t.a.x); }
        case 2u: {
            let hi = powr((m + t.a.y) / (1.0 + t.a.y), t.a.x);
            return s * select(hi, m / t.a.z, m <= vec3<f32>(t.b.x));
        }
        case 3u: {
            let hi = (exp2((v - t.a.w) / t.a.z) - t.a.y) / t.a.x;
            return select((v - t.b.y) / t.b.x, hi, v > vec3<f32>(t.b.w));
        }
        case 4u: {
            let hi = (exp2((v - t.a.w) / t.a.y) - 1.0) / t.a.x;
            let lo = -(exp2((t.a.z - v) / t.a.y) - 1.0) / t.a.x;
            var o = vec3<f32>(0.0);
            if t.b.x != 0.0 { o = (v - t.b.y) / t.b.x; }
            o = select(o, lo, v < vec3<f32>(-t.b.x * t.b.z + t.b.y));
            return select(o, hi, v > vec3<f32>(t.b.x * t.b.z + t.b.y));
        }
        case 5u: {
            let e = powr(min(m, vec3<f32>(1.0)), 1.0 / PQ_M2);
            let n = max(e - PQ_C1, vec3<f32>(0.0)) / (PQ_C2 - PQ_C3 * e);
            return s * 100.0 * powr(n, 1.0 / PQ_M1);
        }
        case 6u: {
            let hi = (exp((m - HLG_C) / HLG_A) + HLG_B) / 12.0;
            let e = s * select(hi, m * m / 3.0, m <= vec3<f32>(0.5));
            return e * HLG_PEAK * pow(max(dot(LUMA_2020, e), 1e-6), 0.2);
        }
        case 10u: {
            let hi = exp((m - HLG_C) / HLG_A) + HLG_B;
            return s * select(hi, m * m * 4.0, m <= vec3<f32>(0.5));
        }
        case 7u: {
            let pt = APPLE_C * (APPLE_RT - APPLE_R0) * (APPLE_RT - APPLE_R0);
            let hi = exp2((v - APPLE_DELTA) / APPLE_GAMMA) - APPLE_BETA;
            let lo = sqrt(max(v, vec3<f32>(0.0)) / APPLE_C) + APPLE_R0;
            return select(lo, hi, v >= vec3<f32>(pt));
        }
        case 8u: {
            let c = v * (1023.0 / 650.0);
            let hi = exp((v * 1023.0 - 619.0) / 150.0);
            return select(hi, c * c * c - 0.0075, v < vec3<f32>(452.0 / 1023.0));
        }
        case 9u: {
            let x = exp2(v * 17.52 - 9.72);
            return select(x, (x - exp2(-16.0)) * 2.0, v <= vec3<f32>((9.72 - 15.0) / 17.52));
        }
        default: { return v; }
    }
}

fn encode(t: Tf, value: vec3<f32>) -> vec3<f32> {
    var v = value;
    if t.kind == 6u {
        let y = max(dot(LUMA_2020, v) / HLG_PEAK, 1e-7);
        v *= pow(y, -0.2 / 1.2) / HLG_PEAK;
    }
    let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), v < vec3<f32>(0.0));
    let m = abs(v);
    let tiny = vec3<f32>(1e-30);
    switch t.kind {
        case 1u: { return s * powr(m, t.a.y); }
        case 2u: {
            let hi = (1.0 + t.a.y) * powr(m, 1.0 / t.a.x) - t.a.y;
            return s * select(hi, m * t.a.z, m <= vec3<f32>(t.a.w));
        }
        case 3u: {
            let hi = t.a.z * log2(max(t.a.x * v + t.a.y, tiny)) + t.a.w;
            return select(t.b.x * v + t.b.y, hi, v > vec3<f32>(t.b.z));
        }
        case 4u: {
            let hi = t.a.y * log2(max(t.a.x * v + 1.0, tiny)) + t.a.w;
            let lo = -t.a.y * log2(max(1.0 - t.a.x * v, tiny)) + t.a.z;
            let o = select(t.b.x * v + t.b.y, lo, v < vec3<f32>(-t.b.z));
            return select(o, hi, v > vec3<f32>(t.b.z));
        }
        case 5u: {
            let y = powr(m / 100.0, PQ_M1);
            return s * powr((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y), PQ_M2);
        }
        case 6u: {
            let hi = HLG_A * log(max(12.0 * m - HLG_B, tiny)) + HLG_C;
            return s * select(hi, sqrt(3.0 * m), m <= vec3<f32>(1.0 / 12.0));
        }
        case 10u: {
            let hi = HLG_A * log(max(m - HLG_B, tiny)) + HLG_C;
            return s * select(hi, sqrt(m) * 0.5, m <= vec3<f32>(1.0));
        }
        case 7u: {
            let d = max(v - APPLE_R0, vec3<f32>(0.0));
            let hi = APPLE_GAMMA * log2(max(v + APPLE_BETA, tiny)) + APPLE_DELTA;
            return select(APPLE_C * d * d, hi, v >= vec3<f32>(APPLE_RT));
        }
        case 8u: {
            let hi = (150.0 * log(max(v, tiny)) + 619.0) / 1023.0;
            return select(hi, 650.0 / 1023.0 * cbrt3(v + 0.0075), v < vec3<f32>(0.328));
        }
        case 9u: {
            let lo = exp2(-16.0) + max(v, vec3<f32>(0.0)) * 0.5;
            return (log2(select(v, lo, v < vec3<f32>(exp2(-15.0)))) + 9.72) / 17.52;
        }
        default: { return v; }
    }
}

