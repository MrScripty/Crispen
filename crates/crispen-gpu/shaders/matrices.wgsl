// Layers of neural networks for graphics cards with units that multiply matrices. They do
// the same as those in `layers.wgsl`.
// `ALL_TOGETHER` is how many invocations such a card has work together. If it has only some
// of them do so, each group of them does the same.
//
// The units take sixteen rows and columns at a time, and are much faster than memory. So
// each group of invocations works out twice as many both ways, and uses everything that it
// reads twice. Four times as many are hardly faster. Arrays of matrices are far slower than
// single ones, which is why there are none.

@group(0) @binding(1) var<storage, read> W: array<f16>;
@group(0) @binding(2) var<storage, read_write> V: array<f16>;

alias A16 = coop_mat16x16<f16, A>;
alias B16 = coop_mat16x16<f16, B>;
alias Sum = coop_mat16x16<f32, C>;

const SIDE: u32 = 32u;

// What an invocation group worked out, row by row. Matrices have to start at whole sixteens
// of bytes, also here, so everything that is shared takes whole sixteens.
var<workgroup> done: array<f32, SIDE * SIDE>;

fn four(i: u32) -> vec4<f32> {
    return vec4<f32>(done[i * 4u], done[i * 4u + 1u], done[i * 4u + 2u], done[i * 4u + 3u]);
}

fn put(at: u32, v: vec4<f32>) {
    V[at] = f16(v.x);
    V[at + 1u] = f16(v.y);
    V[at + 2u] = f16(v.z);
    V[at + 3u] = f16(v.w);
}

// Weights lie row by row, with a row for every channel that goes in.
@compute @workgroup_size(ALL_TOGETHER)
fn wide_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let tokens = S.size.x * S.size.y;
    let from_channels = S.groups_in * 4u;
    let to_channels = S.groups_out * 4u;
    let first = id.xy * SIDE;
    // Behind the last channels, the last ones are taken again. Behind the last tokens is
    // something else, which is not used.
    let right_column = min(first.y + 16u, to_channels - 16u);
    let src = S.src * 4u + first.x * from_channels;
    let src_lower = src + 16u * from_channels;
    let weights = S.weights * 16u + first.y;
    let weights_right = S.weights * 16u + right_column;
    var upper_left = Sum();
    var upper_right = Sum();
    var lower_left = Sum();
    var lower_right = Sum();
    for (var c = 0u; c < from_channels; c += 16u) {
        let upper = coopLoadT<A16>(&V[src + c], from_channels);
        let lower = coopLoadT<A16>(&V[src_lower + c], from_channels);
        let left = coopLoadT<B16>(&W[weights + c * to_channels], to_channels);
        let right = coopLoadT<B16>(&W[weights_right + c * to_channels], to_channels);
        upper_left = coopMultiplyAdd(upper, left, upper_left);
        upper_right = coopMultiplyAdd(upper, right, upper_right);
        lower_left = coopMultiplyAdd(lower, left, lower_left);
        lower_right = coopMultiplyAdd(lower, right, lower_right);
    }
    coopStoreT(upper_left, &done[0], SIDE);
    coopStoreT(upper_right, &done[16], SIDE);
    coopStoreT(lower_left, &done[16u * SIDE], SIDE);
    coopStoreT(lower_right, &done[16u * SIDE + 16u], SIDE);
    workgroupBarrier();
    for (var n = i; n < SIDE * SIDE / 4u; n += ALL_TOGETHER) {
        let place = first + vec2<u32>(n / (SIDE / 4u), n % (SIDE / 4u) * 4u);
        if place.x >= tokens || place.y >= to_channels { continue; }
        let at = place.x * to_channels + place.y;
        let f = S.offsets * 4u + place.y;
        var o = four(n) + vec4<f32>(vec4<f16>(W[f], W[f + 1u], W[f + 2u], W[f + 3u]));
        if S.special == 1u { o = bend(o); }
        if S.special == 2u { o = max(o, vec4<f32>(0.0)); }
        if S.plus != NOTHING {
            let p = S.plus * 4u + at;
            o += vec4<f32>(vec4<f16>(V[p], V[p + 1u], V[p + 2u], V[p + 3u]));
        }
        put(S.dst * 4u + at, o);
    }
}

// Attention to very many keys, see `weigh` in `layers.wgsl`. From one token to the next it
// is `groups_in` groups of channels.
const CHANNELS: u32 = HEAD * 4u;
const PART: u32 = 1024u;

fn keys_here() -> u32 {
    let whole = S.size.x * S.size.y;
    if S.offsets == NOTHING { return whole; }
    let grids = u32(V[S.offsets * 4u]);
    let single = u32(V[S.offsets * 4u + 1u]);
    return select(select(0u, single, S.count == grids), whole, S.count < grids);
}

var<workgroup> known: vec4<u32>;

// The same for all that work together, who may then take different ways because of it.
fn keys_for_all(i: u32) -> u32 {
    if i == 0u { known = vec4<u32>(keys_here()); }
    return workgroupUniformLoad(&known).x;
}

// How well queries fit keys. The fits of a query are a row.
@compute @workgroup_size(ALL_TOGETHER)
fn fit_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let there = id.y * SIDE < keys_for_all(i);
    let end = select(0u, CHANNELS, there);
    let queries = S.size.x * S.size.y;
    let next = S.groups_in * 4u;
    let q = S.src * 4u + id.x * SIDE * next;
    let k = S.plus * 4u + (S.count * queries + id.y * SIDE) * next;
    var upper_left = Sum();
    var upper_right = Sum();
    var lower_left = Sum();
    var lower_right = Sum();
    for (var c = 0u; c < end; c += 16u) {
        let upper = coopLoadT<A16>(&V[q + c], next);
        let lower = coopLoadT<A16>(&V[q + 16u * next + c], next);
        let left = coopLoad<B16>(&V[k + c], next);
        let right = coopLoad<B16>(&V[k + 16u * next + c], next);
        upper_left = coopMultiplyAdd(upper, left, upper_left);
        upper_right = coopMultiplyAdd(upper, right, upper_right);
        lower_left = coopMultiplyAdd(lower, left, lower_left);
        lower_right = coopMultiplyAdd(lower, right, lower_right);
    }
    coopStoreT(upper_left, &done[0], SIDE);
    coopStoreT(upper_right, &done[16], SIDE);
    coopStoreT(lower_left, &done[16u * SIDE], SIDE);
    coopStoreT(lower_right, &done[16u * SIDE + 16u], SIDE);
    workgroupBarrier();
    for (var n = i; n < SIDE * SIDE / 4u && there; n += ALL_TOGETHER) {
        let row = id.x * SIDE + n / (SIDE / 4u);
        put(S.head * 4u + row * queries + id.y * SIDE + n % (SIDE / 4u) * 4u, four(n) * SCALE);
    }
}

// Means of the values of the keys in one part, by the shares that `share_keys` made of the
// fits. Here `plus` is where the values are.
@compute @workgroup_size(ALL_TOGETHER)
fn mix_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let queries = S.size.x * S.size.y;
    let first = id.z * PART;
    let end = min(keys_for_all(i), first + PART);
    let shares = S.head * 4u + id.x * SIDE * queries;
    let next = S.groups_in * 4u;
    let values = S.plus * 4u + S.count * queries * next + id.y * SIDE;
    var upper_left = Sum();
    var upper_right = Sum();
    var lower_left = Sum();
    var lower_right = Sum();
    for (var k = first; k < end; k += 16u) {
        let upper = coopLoadT<A16>(&V[shares + k], queries);
        let lower = coopLoadT<A16>(&V[shares + 16u * queries + k], queries);
        let left = coopLoadT<B16>(&V[values + k * next], next);
        let right = coopLoadT<B16>(&V[values + k * next + 16u], next);
        upper_left = coopMultiplyAdd(upper, left, upper_left);
        upper_right = coopMultiplyAdd(upper, right, upper_right);
        lower_left = coopMultiplyAdd(lower, left, lower_left);
        lower_right = coopMultiplyAdd(lower, right, lower_right);
    }
    coopStoreT(upper_left, &done[0], SIDE);
    coopStoreT(upper_right, &done[16], SIDE);
    coopStoreT(lower_left, &done[16u * SIDE], SIDE);
    coopStoreT(lower_right, &done[16u * SIDE + 16u], SIDE);
    workgroupBarrier();
    let part = S.count * (queries / PART) + id.z;
    for (var n = i; n < SIDE * SIDE / 4u; n += ALL_TOGETHER) {
        let query = part * queries + id.x * SIDE + n / (SIDE / 4u);
        put(S.scores * 4u + query * CHANNELS + id.y * SIDE + n % (SIDE / 4u) * 4u, four(n));
    }
}
