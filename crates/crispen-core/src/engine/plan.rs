//! Turns node graphs into an ordered list of image passes.
//!
//! Runs of nodes that only look at one pixel at a time are fused into a single
//! pass, so a typical grade is one trip over the image no matter how many
//! nodes it has. Only spatial tools and mixers split it.

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::block::{
    self, AXIS_GRID, AXIS_TABLE, CURVE_SIZE, HUE_TABLE, SLICE_TABLE, WARP_HUES, WARP_SATS, film,
    flag, input, light, node, output, sky, stroke, window,
};
use super::edges::{self, Tile};
use super::texture;
use super::tone_curves::{contrast, log_wheels};
use crate::color::aces2;
use crate::color::gamut::Gamut;
use crate::color::perceptual;
use crate::color::render::{self, OutputTransform, ToneMap, ToneScale};
use crate::color::space::ColorSpace;
use crate::color::white;
use crate::dead::DeadPixel;
use crate::depth::DEPTH_SIZE;
use crate::grade::curve::{Curve, Domain};
use crate::grade::graph::{
    BlendMode, Effect, GraphError, INPUT, Node, NodeGraph, NodeId, NodeKind,
};
use crate::grade::tools::*;
use crate::image::Image;
use crate::lut::{Lut, LutKind, LutLibrary};
use crate::mask::{MASK_SIZE, MaskSource};
use crate::math::{self, Mat3};
use crate::script::Script;
use crate::stabilize::{Pose, Stabilizer};

/// Index into [`Plan::textures`].
pub type TexId = usize;

/// The shader entry point (or CPU routine) that runs a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// Pan, zoom, rotate and scale. `f` is the inverse affine map to source
    /// pixels (`x' = f0·x + f1·y + f2`, `y' = f3·x + f4·y + f5`), then the
    /// footprint in source pixels.
    Resample,
    /// Cover dead pixels with what is around them. `u = [parameters, cells in a row]`.
    /// There is a cell for every 64 × 64 pixels. The parameters are the place of each
    /// cell's first entry in them, and then the entries: x, y and reach.
    Repair,
    /// Straighten the picture of a lens. `u = [input block + 1, or 0 to leave
    /// brightness alone]`, `f = [distortion, zoom, red scale, blue scale,
    /// corner gain]`.
    Lens,
    /// Fused nodes. `u = [input block + 1 or 0, output block + 1 or 0, first
    /// entry of the node list, node count, view mode, has key input]`.
    Chain,
    /// Raw qualifier matte. `u = [node]`.
    Qualify,
    /// Clip a matte to its black and white point. `u = [node]`.
    MatteClip,
    /// Weaken or strengthen a matte by the brightness of the picture. Inputs:
    /// matte, picture. `u = [node]`.
    MatteTone,
    /// What the averages for [`Op::MatteFit`] are taken of: the brightness of the
    /// picture, the matte, the brightness squared and times the matte. Inputs:
    /// matte, picture. `u = [node]`.
    MattePack,
    /// How uneven the picture is around each pixel. Input: averages of
    /// [`Op::MattePack`].
    MatteSpread,
    /// The average of a tiny picture. The result is one pixel.
    Average,
    /// How the matte follows from the brightness around each pixel, `a·y + b`.
    /// Inputs: averages of [`Op::MattePack`], and that of [`Op::MatteSpread`]
    /// over the whole picture if `u[0]` is set. `f = [variance that counts as
    /// noise]`, and with the whole picture `f = [most, floor]` of it: less then
    /// counts as noise where the picture is uneven.
    MatteFit,
    /// Inputs: matte, its fit, picture. `u = [node, what]`: the fitted matte (0), or cleaning of black (1) and white (2), which only takes
    /// away or adds. `f = [part of the range that cleaning takes away]`.
    MatteApply,
    /// Per-pixel tools into node space. Inputs: picture, solution of
    /// [`Op::ToneSolve`]. `u = [node, has a solution]`.
    Grade,
    /// The luminance that shadows, highlights and detail go by, and its square, in a
    /// smaller picture. `u = [node, whether to take that of the picture as it is]`.
    ToneLevel,
    /// How the brightness of an area follows from that of a pixel, `a·y + b`: all
    /// of it at strong edges, little in texture. Input: averages of
    /// [`Op::ToneLevel`]. `f = [variance that counts as an edge]`.
    ToneSolve,
    /// The same for contrast pop, where what counts as an edge depends on how uneven the
    /// whole picture is. Inputs: averages of [`Op::ToneLevel`], the mean of
    /// [`Op::MatteSpread`]. `f = [variance that is always small, share of the mean]`.
    PopSolve,
    /// Structure of areas in a range of brightness. Inputs: picture, averages of
    /// [`Op::PopSolve`]. `f = [gain, low, high, softness]`.
    ContrastPop,
    /// How many of the pixels around one have its color, 0..1. `f = [step]`, the
    /// difference between two bands.
    BandShare,
    /// Average of pixels at a spacing that are at most a band away. Inputs: picture,
    /// the picture at first, from which no pixel moves further than half a step.
    /// `u = [spacing]`, `f = [step]`.
    BandSmooth,
    /// Smoothed where there are bands. Inputs: picture, smoothed, averages of
    /// [`Op::BandShare`].
    BandMix,
    /// The next coarser level of a pyramid.
    Halve,
    /// One size of texture, on top of the sizes above it. Inputs: this level, one
    /// `u[0]` levels finer, the sizes above it (half the size).
    /// `u = [levels, weights, has sizes above, is the picture]`, `f = [amount, edge]`
    /// and for the picture `[.., shadows, midtones, highlights, low, high]`. With `u[4] = 1`
    /// the channels are those of [`Op::Opponent`], and behind the weights lie the amount
    /// and edge of color.
    TextureBand,
    /// Brightness, and the color differences Cr and Cb of Rec.709.
    Opponent,
    /// The highest value along a line. `u = [axis, reach]`, `f = [sign]`; the lowest
    /// with a sign of −1.
    Morph,
    /// The highest value of a matte at some places around each pixel, or the lowest
    /// with a sign of −1. `u = [list of places, count, margin to add around the
    /// picture, margin to take away]`, `f = [sign]`.
    Grow,
    /// Average blocks of about `u[0]`² pixels. The blocks divide the picture evenly, so
    /// that a place in the result is the same place of the picture.
    Down,
    /// Gaussian. `u = [axis, reach]`, `f = sigma per channel`.
    Blur,
    /// Edge-aware wavelet step. `u = [spacing]`, `f = [luma, chroma]`.
    /// With `f[2] = 1`, color also stops at edges in brightness.
    Atrous,
    /// Gaussian averages for [`Op::GuideSolve`] of a guide in RGB with a matte in
    /// alpha. `u = [axis, reach, what]`, `f = [sigma]`; averages the values (0),
    /// guide times matte (1), or products of the guide with itself: rr, gg, bb
    /// (2) and rg, rb, gb (3). With the sides of [`Op::ObjectSides`] in alpha, the
    /// colors on the object and their weight (4), those off it (5), and products of
    /// both, rr, gg, bb (6) and rg, rb, gb (7).
    GuideMean,
    /// How the matte follows from the guide around each pixel: the share of red,
    /// green and blue, and a constant. Inputs: the four averages. `f = [variance
    /// that counts as noise]`.
    GuideSolve,
    /// The matte as it follows from the guide. Inputs: guide, solution, matte.
    /// `f = [amount]`.
    GuideApply,
    /// A smaller picture with a matte in alpha. Inputs: picture, matte.
    FilterPack,
    /// How a channel of the picture (`u = [0..2]`) or the matte (3) follows from the
    /// colors around each pixel: shares of red, green and blue, and a constant.
    /// Inputs: averages of [`Op::GuideMean`] of the values, products with the matte,
    /// squares and mixed products. `f = [variance that counts as noise]`.
    FilterSolve,
    /// The picture from averages of three solutions, or with `u = [1]` the matte from
    /// one. Inputs: picture, solutions.
    FilterApply,
    /// `mix(in0, in1, f0)`.
    Lerp,
    /// Smooth color with fine texture. Inputs: picture, without fine texture,
    /// smooth. `f = [amount, texture]`.
    Retouch,
    /// The average color around each place of a tiny linear picture, and how likely it
    /// is that of haze: the darkest channel, less where it is uneven. `u = [reach]`.
    HazeArea,
    /// The color of haze, from [`Op::HazeArea`], or `f` if `u = [1]`. The result is one
    /// pixel.
    HazeLight,
    /// The darkest channel relative to the haze. Inputs: linear picture, haze.
    HazeDark,
    /// What the averages for [`Op::HazeSolve`] are taken of. Inputs: darkest
    /// channel, its lowest value nearby.
    HazePack,
    /// How the lowest value nearby follows from the darkest channel. `f =
    /// [variance that counts as flat]`.
    HazeSolve,
    /// Inputs: picture, solution, haze. `u = [node]`, `f = [amount]`.
    Dehaze,
    /// The color of a green or blue screen in a tiny linear picture, or `f` if `u =
    /// [1]`. The result is one pixel.
    ScreenColor,
    /// Linear light where a screen shows, times how surely that is so in alpha. Inputs:
    /// picture, color. `u = [node]`.
    ScreenWeigh,
    /// Fill in what is hidden from a smaller picture. Inputs: picture, the smaller one.
    ScreenFill,
    /// The key of what stands in front of a screen, or with `u[1] = 1` the picture
    /// without the screen's light. Inputs: picture, the empty screen, and in alpha where
    /// it shows. `u = [node, what]`,
    /// `f = [black, white, spill, spare]`.
    ScreenKey,
    /// What a patch differs by from the picture around it, times 1 in alpha outside of
    /// the patch and 0 inside, averaged over blocks. Inputs: picture, key in alpha. `u =
    /// [without another place, about how many pixels wide the blocks are]`, `f = [pixels to the other place, right and down]`.
    PatchGap,
    /// A step toward values that change as evenly as they can where nothing is known.
    /// Inputs: [`Op::PatchGap`], perhaps smaller, the last step, which may be smaller. `u = [is
    /// the first]`.
    PatchRelax,
    /// Cover what the key selects. Inputs: picture, key in alpha, the last
    /// [`Op::PatchRelax`]. `u = [without another place, add the last input]`, `f` like
    /// [`Op::PatchGap`].
    PatchFill,
    /// Linear light for [`Op::LensBlur`] with the size of the disc in alpha, above
    /// 0 for what is in front of the focus. Inputs: picture, depth. `u = [node,
    /// factor to shrink by, uses depth]`, `f = [radius in small pixels, focus,
    /// sharp, highlights]`.
    LensPrepare,
    /// Gather the discs of what is in front of the focus, or of the rest. `u =
    /// [front, reach, blades]`, `f = [light of a disc with radius 1, curvature,
    /// rotation in radians, width, rim, mirror, highlights]`.
    LensBlur,
    /// Inputs: picture, blurred rest, depth, blurred front. `u` and `f` like
    /// [`Op::LensPrepare`].
    LensApply,
    /// The depth of a tilted focus; the input is not read. `f = [x and y of the way down
    /// per pixel, where the line is on it, half the band, fade above, fade below]`.
    Tilt,
    /// Pools of even color. `u = [samples from the middle to the edge, pixels between
    /// them]`.
    Paint,
    /// The other looks of drawings and screens. See `stylize.rs`.
    Stylize,
    /// Light from another frame, added to that of others. See `trails.rs`.
    Trail,
    /// Another sky: a picture, a drawn one, its light where the key is full, the change of
    /// light for what stands before it, and both together. See `sky.rs`.
    SkyPicture,
    SkyDraw,
    SkyShare,
    SkyGain,
    SkyGaps,
    SkyJoin,
    /// What lies behind the opening of a gate, and the picture in it. See `gate.rs`.
    GateFill,
    Gate,
    /// Purple and green halos: what is around each pixel, where edges are, and the picture
    /// without them. See `halos.rs`.
    HaloPack,
    HaloEdge,
    HaloMend,
    /// Colors that lie apart as behind a prism.
    Prism,
    /// Takes each pixel from another place. `u = [kind, edge, parts, sheet, length of the
    /// sheet]`, `f = [center, amount, size, angle, wave length, phase]` in picture heights.
    Distort,
    /// Dirt and scratches on film. `u = [node, frame, seed]`, `f = [dirt, size in picture
    /// heights, scratches, share of bright ones]`.
    Damage,
    /// Detail of the picture before the grade. See `detail.rs`.
    DetailStat,
    DetailFit,
    DetailBest,
    DetailFrom,
    DetailLack,
    DetailAdd,
    /// What compression leaves. See `jpeg.rs`.
    JpegWaves,
    JpegRound,
    JpegJoin,
    /// What is left of a television signal, and the screen that shows it. See `tv.rs`.
    TvBand,
    Tv,
    /// Unsharp mask. Inputs: picture, blurred picture and, if `u = [1]`, where to
    /// sharpen. `f = [amount, coring]`.
    Sharpen,
    /// Where a blurred picture has edges. `f = [blur in pixels, smallest step in level]`.
    Steps,
    /// Highlights above a threshold in linear light. `u = [node]`, `f = [threshold]`.
    GlowExtract,
    /// Add blurred light. `u = [node]`, `f = [r, g, b, share of the picture's own
    /// light to take away]`.
    GlowAdd,
    /// What sends out rays, in linear light. Inputs: picture, key in alpha. `u = [node,
    /// has key, parallel]`, `f = [threshold, x and y of the origin, shimmer, beams in a
    /// circle or in the picture's height, time, direction]`.
    RaysLight,
    /// Average along the rays: n neighbouring pixels (0); from those, every n-th, with
    /// weights that rise and fall (1) or only fall (2); and from both, in this order,
    /// every n²-th for the whole ray, which begins at once and fades out (3). `u = [n,
    /// which of these, parallel]`, `f = [length, x and y of the origin, direction, part
    /// that fades]`.
    Rays,
    /// Add rays to a picture and keep its alpha. `u = [node, whether the picture is in
    /// the timeline's encoding]`, `f = [r, g, b, haze, size of its clouds, time]`.
    RaysAdd,
    /// One step of a discrete Fourier transform along an axis, after which `before`
    /// times `radix` results belong together. Red and green are one complex number, blue
    /// and alpha another. What lies outside of the input is 0, and a smaller output
    /// only gets the first results. `u = [axis, radix, before, length, whether it is
    /// the inverse, whether alpha counts as 0, where the cosines and sines of all
    /// angles are]`.
    Fourier,
    /// How light of single points spreads behind an iris, with the point in the corner:
    /// what lies left of it or above it is at the other end. The input does not matter.
    /// `u = [list of edges of the iris, how many, list of wavelengths, how many]`, `f =
    /// [angle of the waves at a pixel, area of the iris, power, radius]`.
    StarPattern,
    /// Multiply the transform of a picture by that of a pattern that is the same when
    /// it is turned by half a circle, so that the sum of the pattern counts as 1.
    /// Inputs: picture, pattern.
    StarTimes,
    /// Average of a picture at `n` moments of a movement. `u = [n]`, `f = [x and y of the
    /// center, movement, logarithm of the growth, turn, first moment, time between
    /// moments]`, all for one unit of time.
    Sweep,
    /// The light of each cell of a mosaic. Input: picture in any size. `u = [squares (0)
    /// or hexagons (1)]`, `f = [width of a cell, distance of rows, width and height of the
    /// whole picture]`.
    MosaicCells,
    /// Show the cells. `u` and `f` like [`Op::MosaicCells`].
    Mosaic,
    /// A picture once more, scaled around a place, with the radius of its blur below 0
    /// in alpha. `f = [x and y of the place, size relative to the picture, width by
    /// height, how far its colors lie apart, radius]`.
    Reflect,
    /// Add light to other light. Inputs: light, sum so far. `u = [whether there is a
    /// sum]`, `f = [r, g, b]`.
    AddLight,
    /// Add a lens flare to a picture and keep its alpha. Inputs: picture, light of the
    /// picture in a small size. `u = [node, whether the picture is in the timeline's
    /// encoding, flare, whether the light counts]`.
    Flare,
    /// Join spatial results. Inputs: source, graded, matte, linked key.
    /// `u = [node, has matte, has key, leave the graded one apart]`.
    Finish,
    /// Add to a picture what a branch changed. Inputs: sum so far, the branch's
    /// result, and what it began with.
    Parallel,
    /// Blend a layer over the stack. `u = [mode]`.
    Layer,
    /// Red, green and blue from three images.
    Combine,
    /// First image with the product of both keys.
    KeyMix,
    /// How much of each block of [`Op::Down`] lies within an object's outline.
    /// `u = [mask, block]`, `f` places the result on the mask like in
    /// [`Op::Resample`].
    Object,
    /// Colors that are surely on the object, with 1 in alpha, and surely off it, with
    /// −1. Inputs: picture in blocks, [`Op::Object`] averaged. `u` and `f` like there.
    ObjectSides,
    /// How an object's key follows from the colors around each place: shares of red,
    /// green and blue, and a constant. Inputs: averages of [`Op::GuideMean`] of both
    /// sides, squares with the average of [`Op::Object`] in alpha, and mixed products.
    /// `u` and `f` like there.
    ObjectSolve,
    /// The key as it follows from the picture. Inputs: framed source, solution. `f`
    /// like in [`Op::Object`].
    ObjectFit,
    /// Hair and other fine edges, found by the network in [`super::edges`]. Inputs:
    /// framed source, [`Op::Object`] averaged, the matte so far. `u = [number in
    /// [`Plan::edges`]]`.
    Edges,
    /// What the network found in blocks: how much of it surely belongs to the object, and
    /// the most there is. Inputs: matte before, matte after. `u = [block]`.
    StrandGrid,
    /// The first of both goes on along what the second holds, `u = [steps]` at a time.
    StrandReach,
    /// Takes away what the network added without a connection to the object. Inputs:
    /// matte before, matte after, [`Op::StrandReach`].
    StrandKeep,
    /// An outline as the key of the first image. `u = [invert, multiply with
    /// the image's own key]`.
    ObjectKey,
    /// How near each pixel is, fitted to the edges of the picture. Inputs: framed
    /// source, source at the depth map's size. `u = [depth map]`, `f` like
    /// [`Op::Object`].
    Depth,
    /// Strength of a range of depths. `f = [low, high, low softness, high
    /// softness]`.
    DepthRange,
    /// How surfaces lean: rise to the right and down, and height, all in picture
    /// heights. Where one thing ends in front of another there is no surface, so
    /// jumps in depth count as flat. Input: depth. `u = [reach in pixels]`,
    /// `f = [relief]`.
    Slope,
    /// Add a light. Inputs: picture, slope. `u = [relight block]`.
    Relight,
    /// A channel of a matte file as the key of the first image. Inputs: image,
    /// framed matte. `u = [channel, invert, multiply with the image's own key]`.
    MatteKey,
    /// Where each block of a picture was in a neighbouring frame, in pixels of
    /// this size. Inputs: picture, neighbour, coarser motion. `u = [has
    /// coarser motion, search far]`.
    Motion,
    /// Add a neighbouring frame, limited to differences that look like noise.
    /// Inputs: sum so far, picture, neighbour, motion. `u = [has motion, motion
    /// scale]`, `f = [luma, chroma, gain]`.
    Temporal,
    /// A neighbouring frame moved onto this one. Inputs: neighbour, motion.
    /// `u = [motion scale]`.
    Warp,
    /// The longest vector within reach along one axis, so that a pixel knows what
    /// may pass over it. `u = [axis, reach]`.
    Fastest,
    /// Average along the motion in linear light. Inputs: picture, motion, longest
    /// motion nearby. `u = [node, motion scale]`, `f = [half the exposure in
    /// frames, longest way in pixels]`.
    MotionBlur,
    /// The logarithm of the light in blocks of `u[1]`² pixels, and in alpha how
    /// far it is above black. `u = [node, factor]`.
    FlickerLevel,
    /// How much brighter a neighbouring frame is, times a weight in alpha.
    /// Inputs: level, the neighbour's level, a first guess. With a guess (`u[0]`)
    /// what is far from it counts less, since something else moved there.
    FlickerShift,
    /// Add up what frames differ by, and in alpha how many count. Inputs: sum,
    /// first guess, final shift. `u = [is the first]`.
    FlickerSum,
    /// Inputs: picture, sum. `u = [node]`, `f = [amount]`.
    FlickerFix,
    /// How much a pixel stands out from both neighbours. Inputs: picture,
    /// earlier, later. `f = [threshold]`.
    FindDirt,
    /// Replace what [`Op::FindDirt`] found. Inputs: picture, earlier, later,
    /// found.
    FixDirt,
    /// Both eyes of a stereoscopic picture in one. Inputs: left, right.
    /// `u = [arrangement]`.
    Eyes,
    /// Run [`Plan::effects`]`[u[0]]` on the input.
    Effect,
}

/// Frames on each side that the fast neural noise reduction looks at.
pub const DENOISE_REACH: u32 = 2;

#[derive(Debug, Clone, PartialEq)]
pub enum EffectKind {
    Plugin(Effect),
    /// Both engines run these themselves.
    Script(Arc<Script>, BTreeMap<String, serde_json::Value>),
    /// Neural noise reduction for noise of this standard deviation. With other frames
    /// it goes by [`DENOISE_REACH`] on each side, in order.
    Denoise(f32),
}

impl EffectKind {
    pub fn name(&self) -> &str {
        match self {
            Self::Plugin(e) => &e.plugin,
            Self::Script(s, _) => &s.sources.main,
            Self::Denoise(_) => "AI noise reduction",
        }
    }
}

/// Something to run on an image in the timeline's space, or a node's.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectCall {
    pub kind: EffectKind,
    /// Frame of the clip that is being processed.
    pub frame: u32,
    /// Height of the image relative to the source at full resolution.
    pub scale: f64,
    /// The key that is connected to the node, in alpha.
    pub key: Option<TexId>,
    /// What the node receives at other frames, which it asked for with an
    /// [`EffectReach`].
    pub others: Vec<(u32, TexId)>,
}

/// Other frames that an effect wants to see for the one that is being rendered.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectReach {
    pub effect: Effect,
    pub frames: Vec<u32>,
}

/// What an effect works on.
#[derive(Debug, Clone)]
pub struct EffectInput {
    pub picture: Image,
    /// See [`EffectCall`].
    pub key: Option<Image>,
    pub others: Vec<(u32, Image)>,
}

/// Runs the effects of a plan. The alpha of the result is the node's key.
pub trait EffectHost {
    fn run(&mut self, call: &EffectCall, input: EffectInput) -> Result<Image, EffectError>;
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("effect `{plugin}`: {message}")]
pub struct EffectError {
    pub plugin: String,
    pub message: String,
}

/// Refuses every effect.
pub struct NoEffects;

impl EffectHost for NoEffects {
    fn run(&mut self, call: &EffectCall, _: EffectInput) -> Result<Image, EffectError> {
        Err(EffectError {
            plugin: call.kind.name().to_owned(),
            message: "this renderer does not run effects".into(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pass {
    pub op: Op,
    pub inputs: [Option<TexId>; 4],
    pub output: TexId,
    pub u: [u32; 8],
    pub f: [f32; 8],
}

/// A picture that a plan reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFrame {
    /// A matte file or another sky, or `None` for the clip.
    pub matte: Option<MatteFile>,
    pub frame: u32,
    pub texture: TexId,
}

/// About a file used as a matte or as another sky.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatteInfo {
    pub size: [u32; 2],
    pub frames: u32,
    /// Of its colors.
    pub space: ColorSpace,
}

/// A texture that has nothing to do with the picture, and so stays the same until the
/// settings change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kept {
    pub texture: TexId,
    /// Tells its contents apart from others, also between plans.
    pub key: u64,
    /// The passes that make it, and nothing else that is needed.
    pub passes: std::ops::Range<usize>,
}

/// Everything needed to render one frame.
#[derive(Debug, Clone)]
pub struct Plan {
    /// Pictures that have to be supplied. The first is always the clip's frame
    /// itself, as texture 0.
    pub sources: Vec<SourceFrame>,
    pub effects: Vec<EffectCall>,
    /// For each [`Op::Edges`] the parts of the picture that it works on.
    pub edges: Vec<Vec<Tile>>,
    pub passes: Vec<Pass>,
    /// What the next frame may need again.
    pub kept: Vec<Kept>,
    /// Size of every texture.
    pub textures: Vec<[u32; 2]>,
    pub params: Vec<f32>,
    pub luts: Arc<Vec<f32>>,
    /// Identifies the contents of `luts`; 0 when no table is used.
    pub luts_key: u64,
    pub output: TexId,
}

impl Plan {
    /// Textures that a pass reads.
    pub fn read_by<'a>(&'a self, p: &'a Pass) -> impl Iterator<Item = TexId> + 'a {
        let call = (p.op == Op::Effect).then(|| &self.effects[p.u[0] as usize]);
        let more = call.into_iter().flat_map(|c| {
            let others = c.others.iter().map(|o| o.1);
            others.chain(c.key)
        });
        p.inputs.iter().flatten().copied().chain(more)
    }

    /// Leave out passes whose result nobody reads, such as those for a frame that shows
    /// another one.
    fn drop_unused(&mut self) {
        let mut read = vec![false; self.textures.len()];
        read[self.output] = true;
        for k in &self.kept {
            read[k.texture] = true;
        }
        let mut stays = vec![false; self.passes.len()];
        for (p, stays) in self.passes.iter().zip(&mut stays).rev() {
            if read[p.output] {
                *stays = true;
                self.read_by(p).for_each(|t| read[t] = true);
            }
        }
        let mut stays = stays.into_iter();
        self.passes.retain(|_| stays.next() == Some(true));
    }
}

/// Geometric adjustment of the picture, applied before grading.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sizing {
    /// Fractions of the frame.
    pub pan: f32,
    pub tilt: f32,
    pub zoom: f32,
    /// Degrees, clockwise.
    pub rotation: f32,
    pub flip_x: bool,
    pub flip_y: bool,
}

impl Default for Sizing {
    fn default() -> Self {
        Self {
            pan: 0.0,
            tilt: 0.0,
            zoom: 1.0,
            rotation: 0.0,
            flip_x: false,
            flip_y: false,
        }
    }
}

impl Sizing {
    /// Where a picture of size `to` takes its pixels from: the affine map from
    /// its pixels to those of the source, and the source pixels each covers.
    fn placement(&self, from: [u32; 2], to: [u32; 2]) -> [f32; 7] {
        let ([sw, sh], [dw, dh]) = (from, to);
        // Fit the source inside the output, then apply the user's transform.
        let fit = (dw as f32 / sw as f32).min(dh as f32 / sh as f32);
        let scale = fit * self.zoom.max(0.01);
        let (sn, cs) = self.rotation.to_radians().sin_cos();
        let (fx, fy) = (
            if self.flip_x { -1.0 } else { 1.0 },
            if self.flip_y { -1.0 } else { 1.0 },
        );
        let (a, b) = (cs / scale * fx, sn / scale * fx);
        let (c, d) = (-sn / scale * fy, cs / scale * fy);
        let (cx, cy) = (dw as f32 * (0.5 + self.pan), dh as f32 * (0.5 + self.tilt));
        let (ox, oy) = (sw as f32 * 0.5, sh as f32 * 0.5);
        [
            a,
            b,
            ox - a * cx - b * cy,
            c,
            d,
            oy - c * cx - d * cy,
            (1.0 / scale).max(1.0),
        ]
    }
}

/// Correction of the lens that took the picture, before everything else.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Lens {
    /// −1..1. Positive straightens the bulging lines of wide lenses, negative
    /// those that bend inward.
    pub distortion: f32,
    /// −1..1. Moves red, or blue, outward to remove colored fringes.
    pub red_fringe: f32,
    pub blue_fringe: f32,
    /// −1..1. Moves them further the closer they are to the corners, for lenses whose
    /// fringes do not grow evenly.
    pub red_edge: f32,
    pub blue_edge: f32,
    /// 0..1. Brightens the corners; 1 is two stops.
    pub vignette: f32,
}

impl Lens {
    fn bend(&self) -> [f32; 2] {
        let bend = self.distortion.clamp(-1.0, 1.0) * 0.35;
        // Lines bent inward move the edges in; enlarge to keep them outside.
        [bend, 1.0 / (1.0 - bend).max(1.0)]
    }

    /// The point of the recorded picture seen at a point of the corrected one, both as
    /// fractions of width and height.
    pub fn to_source(&self, size: [u32; 2], at: [f32; 2]) -> [f32; 2] {
        let [bend, zoom] = self.bend();
        let [w, h] = size.map(|s| s as f32);
        let [x, y] = at.map(|v| v - 0.5);
        let far = 4.0 * ((x * w).powi(2) + (y * h).powi(2)) / (w * w + h * h);
        let k = (1.0 - bend * far * zoom * zoom) * zoom;
        [x, y].map(|v| 0.5 + v * k)
    }

    /// Reverses [`Lens::to_source`].
    pub fn from_source(&self, size: [u32; 2], at: [f32; 2]) -> [f32; 2] {
        let mut p = at;
        for _ in 0..30 {
            let there = self.to_source(size, p);
            p = std::array::from_fn(|k| p[k] + (at[k] - there[k]) * 0.8);
        }
        p
    }
}

impl Default for Lens {
    fn default() -> Self {
        Self {
            distortion: 0.0,
            red_fringe: 0.0,
            blue_fringe: 0.0,
            red_edge: 0.0,
            blue_edge: 0.0,
            vignette: 0.0,
        }
    }
}

/// Where a frame of the source ends up in the picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Framing {
    /// Adjustment against camera shake, which comes first.
    pub steady: Pose,
    pub sizing: Sizing,
}

impl Framing {
    /// Like [`Sizing::placement`].
    fn placement(&self, from: [u32; 2], to: [u32; 2]) -> [f32; 7] {
        let f = self.sizing.placement(from, to);
        if self.steady == Pose::STILL {
            return f;
        }
        let back = self.steady.inverse();
        let m = back.matrix(from.map(|s| s as f32));
        let row = |r: [f32; 3]| {
            [
                r[0] * f[0] + r[1] * f[3],
                r[0] * f[1] + r[1] * f[4],
                r[0] * f[2] + r[1] * f[5] + r[2],
            ]
        };
        let [a, b, x] = row([m[0], m[1], m[2]]);
        let [c, d, y] = row([m[3], m[4], m[5]]);
        [a, b, x, c, d, y, a.hypot(c).max(1.0)]
    }

    /// The point of the source seen at a point of the framed picture. Both are
    /// fractions of width and height.
    pub fn to_source(&self, source: [u32; 2], at: [f32; 2]) -> [f32; 2] {
        let [a, b, x, c, d, y, _] = self.placement(source, source);
        let size = source.map(|s| s as f32);
        let p = [at[0] * size[0], at[1] * size[1]];
        [
            (a * p[0] + b * p[1] + x) / size[0],
            (c * p[0] + d * p[1] + y) / size[1],
        ]
    }

    /// Reverses [`Framing::to_source`].
    pub fn from_source(&self, source: [u32; 2], at: [f32; 2]) -> [f32; 2] {
        let [a, b, x, c, d, y, _] = self.placement(source, source);
        let size = source.map(|s| s as f32);
        let p = [at[0] * size[0] - x, at[1] * size[1] - y];
        let det = a * d - b * c;
        [
            (d * p[0] - b * p[1]) / det / size[0],
            (a * p[1] - c * p[0]) / det / size[1],
        ]
    }
}

impl From<Sizing> for Framing {
    fn from(sizing: Sizing) -> Self {
        Self {
            steady: Pose::STILL,
            sizing,
        }
    }
}

/// Which image to produce. `graph` indexes [`RenderRequest::graphs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Final,
    /// The image leaving one node, or entering the graph for [`INPUT`].
    Node { graph: usize, node: NodeId },
    /// A node's key as a grey image.
    Matte { graph: usize, node: NodeId },
    /// The keyed region in color over flat grey.
    Highlight { graph: usize, node: NodeId },
    /// The source with color management but no grade.
    Ungraded,
}

pub struct RenderRequest<'a> {
    /// Applied in order: group, clip, timeline.
    pub graphs: &'a [&'a NodeGraph],
    pub luts: &'a LutLibrary,
    pub source_size: [u32; 2],
    /// Usually the source size; smaller for proxies and thumbnails.
    pub output_size: [u32; 2],
    pub source_space: ColorSpace,
    pub timeline: ColorSpace,
    pub output: &'a OutputTransform,
    /// Table in [`LutLibrary`] that replaces the output transform, mapping the
    /// timeline signal to display code values.
    pub output_lut: Option<&'a str>,
    /// Pixels of the clip's frames to cover, before everything else.
    pub dead: &'a [DeadPixel],
    pub lens: Lens,
    pub sizing: Sizing,
    pub stabilizer: Option<&'a Stabilizer>,
    /// Width to height ratio outside which the finished picture is black.
    pub blanking: Option<f32>,
    /// The files that [`ExternalMatte`]s and [`Sky`]s refer to, by path.
    pub mattes: &'a HashMap<MatteFile, MatteInfo>,
    /// Outlines that [`ObjectMask`]s refer to.
    pub masks: &'a dyn MaskSource,
    /// Other frames that effects want to see. Those not listed see only their own.
    pub reach: &'a [EffectReach],
    pub frame: u32,
    /// Length of the clip, which limits the neighbours a plan may ask for.
    pub frames: u32,
    pub view: View,
    /// Stop in the timeline's space instead of converting for a display.
    pub keep_timeline: bool,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PlanError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error("no lookup table named `{0}`")]
    MissingLut(String),
    #[error("no script named `{0}`")]
    MissingScript(String),
    #[error("the matte `{0}` is not available")]
    MissingMatte(MatteFile),
    #[error("image dimensions must be nonzero")]
    EmptyImage,
}

/// An image that may still be waiting to be fused into a later pass.
#[derive(Clone)]
struct Lazy {
    source: TexId,
    /// The source is still in its file encoding.
    raw: bool,
    key_from: Option<TexId>,
    nodes: Vec<usize>,
}

struct Builder<'a> {
    rq: &'a RenderRequest<'a>,
    passes: Vec<Pass>,
    kept: Vec<Kept>,
    textures: Vec<[u32; 2]>,
    params: Vec<f32>,
    input_block: usize,
    /// The framed but ungraded picture; carries the source's alpha.
    base: TexId,
    /// Tables used so far, in packing order.
    luts: Vec<String>,
    sources: Vec<SourceFrame>,
    /// Steadying of each frame; empty when there is none.
    steady: Vec<Pose>,
    /// Pictures already straightened, by the texture they came from.
    straight: HashMap<TexId, TexId>,
    /// Frames without their dead pixels, by the texture they came from.
    whole: HashMap<TexId, TexId>,
    /// Where the parameters list the dead pixels, once they do.
    dead: Option<usize>,
    effects: Vec<EffectCall>,
    edges: Vec<Vec<Tile>>,
    /// Frame being processed: the request's, or a neighbour of it.
    frame: u32,
    /// The frame whose picture is complete. Tools that look at neighbours leave those
    /// neighbours as they are.
    now: u32,
    /// The picture as it came into the graph, if one of its nodes needs that.
    original: Option<TexId>,
    /// Graphs already applied, and the node each one ended at.
    done: Vec<(&'a NodeGraph, NodeId)>,
}

/// The strongest noise that the network for stills was trained with, as a standard
/// deviation of code values.
const AI_NOISE: f32 = 50.0 / 255.0;

/// Light that a black offset of 1 adds to black.
const BLACK_OFFSET: f32 = 0.01125;

/// Where a zone starts, in stops from mid grey, and the stops it takes to act
/// fully. A lift of dark tones, or a darkening of bright ones, is spread so
/// that tones keep their order. `end` is where the previous zone of the same
/// side stopped, if it was spread.
fn ramp_of(z: &HdrZone, above: bool, end: &mut Option<f32>) -> [f32; 2] {
    const STEEPEST: f32 = 0.7233;
    // Zones above mid grey mirror those below.
    let side = if above { -1.0 } else { 1.0 };
    let mut start = z.range.clamp(-8.0, 8.0) * side;
    let mut width = (z.falloff.clamp(0.0, 1.0) * (8.0 + start)).max(0.02);
    let needed = z.exposure * side / STEEPEST;
    if needed > width {
        width = needed;
        start = start.min(end.unwrap_or(start));
        *end = Some(start - width);
    } else {
        *end = None;
    }
    [start * side, width]
}

/// Luma weights of the saturation and hue controls.
const SATURATION_LUMA: [f32; 3] = [0.21, 0.70, 0.09];

/// Scale the distance from grey and turn it around the grey axis. A positive
/// angle in degrees moves red toward yellow.
fn saturation_matrix(saturation: f32, hue: f32) -> [[f32; 3]; 3] {
    let (sn, cs) = hue.to_radians().sin_cos();
    let [wr, wg, wb] = SATURATION_LUMA;
    // Turns B−Y and R−Y. The factors make the circle a slight ellipse.
    let turn = [
        [cs - 0.006 * sn, -0.978 * sn],
        [1.0226 * sn, cs + 0.006 * sn],
    ];
    let unit = |i: usize, c: usize| (i == c) as u32 as f32;
    let column = |c: usize| {
        let y = SATURATION_LUMA[c];
        let (by, ry) = (unit(2, c) - y, unit(0, c) - y);
        let [by, ry] = turn.map(|r| (r[0] * by + r[1] * ry) * saturation);
        [y + ry, y - (wr * ry + wb * by) / wg, y + by]
    };
    let c = [column(0), column(1), column(2)];
    std::array::from_fn(|row| std::array::from_fn(|k| c[k][row]))
}

/// Build the passes for one frame.
pub fn plan<'a>(rq: &'a RenderRequest<'a>) -> Result<Plan, PlanError> {
    if rq.source_size.contains(&0) || rq.output_size.contains(&0) {
        return Err(PlanError::EmptyImage);
    }
    let mut b = Builder {
        rq,
        passes: Vec::new(),
        kept: Vec::new(),
        textures: vec![rq.source_size],
        params: Vec::new(),
        input_block: 0,
        base: 0,
        luts: Vec::new(),
        sources: vec![SourceFrame {
            matte: None,
            frame: rq.frame,
            texture: 0,
        }],
        steady: rq.stabilizer.map_or_else(Vec::new, |s| {
            s.corrections(rq.source_size[0] as f32 / rq.source_size[1] as f32)
        }),
        straight: HashMap::new(),
        whole: HashMap::new(),
        dead: None,
        effects: Vec::new(),
        edges: Vec::new(),
        frame: rq.frame,
        now: rq.frame,
        original: None,
        done: Vec::new(),
    };
    b.input_block = b.pack_input();
    let whole = b.repair(0);
    let source = b.straighten(whole, true);
    b.base = b.resample(source);
    let mut current = Lazy::raw(b.base);

    let (last_graph, target) = match rq.view {
        View::Final => (rq.graphs.len(), None),
        View::Ungraded => (0, None),
        View::Node { graph, node }
        | View::Matte { graph, node }
        | View::Highlight { graph, node } => ((graph + 1).min(rq.graphs.len()), Some(node)),
    };
    let mut alphas = Vec::new();
    for (i, graph) in rq.graphs[..last_graph].iter().enumerate() {
        let target = if i + 1 == last_graph { target } else { None };
        let target = target.unwrap_or(graph.output);
        let alpha = graph.alpha.filter(|_| rq.view == View::Final);
        let (picture, key) = b.graph(graph, target, alpha, current)?;
        current = picture;
        alphas.extend(key);
        b.done.push((graph, target));
    }
    let mode = match rq.view {
        View::Matte { .. } => 1,
        View::Highlight { .. } => 2,
        _ => 0,
    };
    let out_block = b.pack_output()?;
    let mut output = b.emit_chain(current, Some(out_block), mode);
    for key in alphas {
        output = b.pass(Op::KeyMix, &[output, key], b.size(), &[0], &AS_IT_IS);
    }
    let packed = rq.luts.pack(&b.luts);
    let mut plan = Plan {
        sources: b.sources,
        effects: b.effects,
        edges: b.edges,
        passes: b.passes,
        kept: b.kept,
        textures: b.textures,
        params: b.params,
        luts: packed.data,
        luts_key: packed.key,
        output,
    };
    plan.drop_unused();
    Ok(plan)
}

/// Gain, offset and inversion of a key that is used unchanged.
const AS_IT_IS: [f32; 3] = [1.0, 0.0, 0.0];

/// What to show of a stereoscopic shot. Other shots have only one picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Eyes {
    #[default]
    Left,
    Right,
    /// Each eye squeezed to half the width.
    SideBySide,
    /// Each eye squeezed to half the height, left above right.
    TopBottom,
    /// Red from the left eye, green and blue from the right.
    Anaglyph,
    /// Grey where both agree.
    Difference,
}

/// Join two finished pictures of one size, or `None` for a single eye.
pub fn join_eyes(eyes: Eyes, size: [u32; 2]) -> Option<Plan> {
    let how = match eyes {
        Eyes::Left | Eyes::Right => return None,
        Eyes::SideBySide => 0,
        Eyes::TopBottom => 1,
        Eyes::Anaglyph => 2,
        Eyes::Difference => 3,
    };
    let source = |texture| SourceFrame {
        matte: None,
        frame: 0,
        texture,
    };
    Some(Plan {
        sources: vec![source(0), source(1)],
        effects: Vec::new(),
        edges: Vec::new(),
        passes: vec![Pass {
            op: Op::Eyes,
            inputs: [Some(0), Some(1), None, None],
            output: 2,
            u: [how, 0, 0, 0, 0, 0, 0, 0],
            f: [0.0; 8],
        }],
        kept: Vec::new(),
        textures: vec![size; 3],
        params: Vec::new(),
        luts: Arc::default(),
        luts_key: 0,
        output: 2,
    })
}

/// The finest level worth searching: below it, vectors hardly improve but cost
/// four times as much.
fn finest(levels: &[(TexId, [u32; 2])]) -> usize {
    levels.iter().position(|(_, s)| s[1] <= 600).unwrap_or(0)
}

/// Pixels of the picture per pixel of its motion.
fn motion_scale(levels: &[(TexId, [u32; 2])]) -> u32 {
    2 << finest(levels)
}

/// Largest radius of a spatial tool as a fraction of image height.
const MAX_RADIUS: f32 = 0.25;

/// Most neighbouring frames read on each side.
const MAX_TEMPORAL: u32 = 5;

/// Farthest that motion blur reaches to each side, as a fraction of image height.
const MAX_STREAK: f32 = 0.05;

/// How far a post-filter looks for edges at most, as a fraction of image height.
const GUIDE_REACH: f32 = 0.012;

/// Differences of the picture that a post-filter takes for noise, squared.
const GUIDE_NOISE: f32 = 2e-5;

/// How far around a place colors tell the object from what is behind it, how blurred
/// an outline shows what is surely on either side, and the reach of the filter that
/// joins strands, in cells of the outline. The noise it expects, squared.
const OBJECT_FAR: f32 = 8.0;
const OBJECT_NEAR: f32 = 1.42;
const OBJECT_JOIN: f32 = 0.89;
const OBJECT_NOISE: f32 = 1e-4;

/// What the matte is freed of, in the numbers of [`Op::MatteApply`].
#[derive(Clone, Copy, PartialEq)]
enum MatteCleaning {
    Noise = 0,
    Black = 1,
    White = 2,
}

/// Differences in brightness that shadows, highlights and detail take for the edge
/// of an area, squared, as in DaVinci Resolve.
const TONE_EDGE: f32 = 0.01;
/// What contrast pop takes for an edge, see [`Op::PopSolve`]. Measured in DaVinci
/// Resolve, whose results these give to within rounding.
const POP_EDGE: [f32; 2] = [0.002, 0.02];

/// Differences in brightness and color that skin smoothing takes for a blemish
/// and not for an edge.
const BLEMISH: [f32; 2] = [0.06, 0.03];
/// The blur in which skin smoothing looks for edges, as a fraction of its
/// size, and the smallest step in level that is one.
const SKIN_EDGE: [f32; 2] = [0.2, 0.07];

/// Radius up to which lens blur gathers every pixel of a disc. For larger discs
/// the picture is shrunk first.
const LARGEST_DISC: f32 = 12.0;

/// How much light a disc of [`Op::LensBlur`] with radius 1 collects.
fn disc_light(l: &LensBlur) -> f32 {
    // Its outline, from the middle of a blade to a corner.
    const STEPS: usize = 64;
    let half = std::f32::consts::PI / l.blades.max(3) as f32;
    let outline = |i: usize| {
        let angle = (i as f32 + 0.5) / STEPS as f32 * half;
        1.0 / blade(angle.cos() / half.cos(), l.curvature)
    };
    let area = match l.blades {
        0..3 => std::f32::consts::PI,
        _ => {
            let square = (0..STEPS).map(|i| outline(i).powi(2)).sum::<f32>() / STEPS as f32;
            std::f32::consts::PI * square
        }
    };
    // Up to a part of the radius. The rim alone changes nothing.
    let within = |r: f32| r * r + l.rim * (r.powi(4) - r * r);
    area * (1.0 - within(l.mirror))
}

/// Distance from the center of a polygon, relative to the straight distance, once its
/// sides are curved.
pub(super) fn blade(straight: f32, curvature: f32) -> f32 {
    let k = if curvature > 0.0 {
        1.0 - curvature
    } else {
        1.0 - 3.0 * curvature
    };
    1.0 + (straight - 1.0) * k
}

/// Steps for a fast Fourier transform of at least `least` numbers: their product is the
/// length.
fn fourier_steps(least: u32) -> Vec<u32> {
    let steps = |length: u32| {
        let (mut rest, mut steps) = (length, Vec::new());
        for radix in [5, 8, 6, 4, 3, 2] {
            while rest.is_multiple_of(radix) {
                rest /= radix;
                steps.push(radix);
            }
        }
        (rest == 1).then_some(steps)
    };
    // Each step reads as many numbers as its radix, and has some work of its own.
    let work = |s: &Vec<u32>| s.iter().product::<u32>() * s.iter().map(|r| r + 4).sum::<u32>();
    let lengths = least.max(2)..=least.max(2).next_power_of_two();
    let all = lengths.filter_map(steps);
    all.min_by_key(work).expect("powers of two can be split")
}

/// The edges of an iris as x and y of their middle and of half their length. Its corners
/// are at 0.5 from the center.
fn iris(s: &Starburst) -> Vec<f32> {
    let blades = s.blades.max(3);
    let parts = if s.curvature == 0.0 { 1 } else { 6 };
    let half = std::f32::consts::PI / blades as f32;
    let corner = |i: u32| {
        let along = (i % parts) as f32 / parts as f32 * 2.0 - 1.0;
        let distance = blade((along * half).cos() / half.cos(), s.curvature);
        // The middle of a blade is at the top, as in a lens blur.
        let angle = (i as f32 / parts as f32 * 2.0 - 1.0) * half + s.rotation.to_radians();
        let [x, y] = [angle.sin(), -angle.cos()].map(|v| v * 0.5 / distance);
        let wide = s.oval.clamp(0.2, 5.0).sqrt();
        [x / wide, y * wide]
    };
    let edge = |i| {
        let (a, b) = (corner(i), corner((i + 1) % (blades * parts)));
        let (x, y) = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0);
        [x, y, (b[0] - a[0]) / 2.0, (b[1] - a[1]) / 2.0]
    };
    (0..blades * parts).flat_map(edge).collect()
}

/// Half the sum of the cross products of its corners.
fn outline_area(edges: &[f32]) -> f32 {
    let edges = edges.as_chunks::<4>().0;
    edges.iter().map(|[x, y, dx, dy]| x * dy - y * dx).sum()
}

/// How many wavelengths stand for all of the light.
pub(super) const WAVES: usize = 48;

/// Wavelengths as what 550 nm is divided by them, and how much of each red, green and blue
/// see. `rainbow` is 0 if they all see the same.
fn wavelengths(rainbow: f32) -> [[f32; 4]; WAVES] {
    const ENDS: [f32; 2] = [680.0, 420.0];
    // Middle and width of what each color sees.
    const SEEN: [[f32; 2]; 3] = [[605.0, 30.0], [545.0, 32.0], [460.0, 24.0]];
    let wave = |i: usize| {
        let [a, b] = ENDS.map(|e| 550.0 / e);
        a + (b - a) * i as f32 / (WAVES - 1) as f32
    };
    // Steps are even in frequency, and so are shorter at short wavelengths.
    let seen = |i: usize, [middle, width]: [f32; 2]| {
        let away = (550.0 / wave(i) - middle) / width;
        (-0.5 * away * away).exp() / wave(i).powi(2)
    };
    let sums = SEEN.map(|c| (0..WAVES).map(|i| seen(i, c)).sum::<f32>());
    std::array::from_fn(|i| {
        let one = |c: usize| seen(i, SEEN[c]) / sums[c];
        let even = (one(0) + one(1) + one(2)) / 3.0;
        let [r, g, b] = [0, 1, 2].map(|c| even + (one(c) - even) * rainbow);
        [wave(i), r, g, b]
    })
}

/// Largest per-axis Gaussian sigma handled without first shrinking the image.
const MAX_SIGMA: f32 = 5.0;

impl<'a> Builder<'a> {
    fn texture(&mut self, size: [u32; 2]) -> TexId {
        self.textures.push(size);
        self.textures.len() - 1
    }

    fn pass(&mut self, op: Op, inputs: &[TexId], size: [u32; 2], u: &[u32], f: &[f32]) -> TexId {
        let output = self.texture(size);
        let mut p = Pass {
            op,
            inputs: [None; 4],
            output,
            u: [0; 8],
            f: [0.0; 8],
        };
        for (slot, &i) in p.inputs.iter_mut().zip(inputs) {
            *slot = Some(i);
        }
        p.u[..u.len()].copy_from_slice(u);
        p.f[..f.len()].copy_from_slice(f);
        self.passes.push(p);
        output
    }

    fn block(&mut self, len: usize) -> usize {
        let at = self.params.len();
        self.params.resize(at + len, 0.0);
        at
    }

    fn put(&mut self, at: usize, values: &[f32]) {
        self.params[at..at + values.len()].copy_from_slice(values);
    }

    fn put_transfer(&mut self, at: usize, space: ColorSpace) {
        let t = space.transfer.params();
        self.params[at] = t.kind as f32;
        self.put(at + 1, &t.p);
    }

    fn put_matrix(&mut self, at: usize, m: &Mat3) {
        self.put(at, &math::to_f32(m));
    }

    /// The script that an effect runs, if it is one.
    fn script(&self, effect: &Effect) -> Result<Option<Arc<Script>>, PlanError> {
        let found = effect.script().map(|name| {
            let script = self.rq.luts.script(name).cloned();
            script.ok_or_else(|| PlanError::MissingScript(name.to_owned()))
        });
        found.transpose()
    }

    /// Reserve a lookup table for this render and return its offset.
    fn table(&mut self, name: &str) -> Result<(&'a Lut, usize), PlanError> {
        let rq = self.rq;
        let lut = rq
            .luts
            .get(name)
            .ok_or_else(|| PlanError::MissingLut(name.to_owned()))?;
        let before = self
            .luts
            .iter()
            .position(|n| n == name)
            .unwrap_or(self.luts.len());
        let offset = self.luts[..before]
            .iter()
            .filter_map(|n| rq.luts.get(n))
            .map(|l| l.data.len() * 3)
            .sum();
        if before == self.luts.len() {
            self.luts.push(name.to_owned());
        }
        Ok((lut, offset))
    }

    // ── Geometry ────────────────────────────────────────────────────────────

    /// Framing of the frame being processed.
    fn framing(&self) -> Framing {
        self.framing_at(self.rq.stabilizer.map_or(0, |s| s.index(self.frame)))
    }

    /// Framing of a place on the stabilizer's path.
    fn framing_at(&self, at: usize) -> Framing {
        Framing {
            steady: self.steady.get(at).copied().unwrap_or(Pose::STILL),
            sizing: self.rq.sizing,
        }
    }

    fn resample(&mut self, source: TexId) -> TexId {
        let framing = self.framing();
        if self.rq.source_size == self.size() && framing == Sizing::default().into() {
            return source;
        }
        let f = framing.placement(self.rq.source_size, self.size());
        self.pass(Op::Resample, &[source], self.size(), &[], &f)
    }

    /// The ungraded picture as framed.
    fn framed(&mut self) -> TexId {
        if self.frame == self.rq.frame {
            return self.base;
        }
        let source = self.source(self.frame);
        self.resample(source)
    }

    /// The ungraded picture as framed and as small as a depth map, and where a
    /// framed pixel lies in the small one. The map is fitted to it.
    fn guides(&mut self, cells: usize) -> ([TexId; 2], [f32; 6]) {
        let source = self.source(self.frame);
        let framed = self.framed();
        let [w, h] = self.rq.source_size.map(|s| s as f32 / cells as f32);
        let f = [w, 0.0, 0.0, 0.0, h, 0.0, w.min(h).max(1.0)];
        let small = self.pass(Op::Resample, &[source], [cells as u32; 2], &[], &f);
        ([framed, small], self.on_map(cells))
    }

    /// Where a framed pixel lies on a map of the source with `cells` in each direction.
    fn on_map(&self, cells: usize) -> [f32; 6] {
        let [w, h] = self.rq.source_size.map(|s| s as f32 / cells as f32);
        let [a, b, x, c, d, y, _] = self.framing().placement(self.rq.source_size, self.size());
        [a / w, b / w, x / w, c / h, d / h, y / h]
    }

    /// An object's outline at the size of the picture. Its cells are several pixels
    /// large, so what lies near it is judged by color: Fisher's linear discriminant
    /// finds the direction in which colors that are surely on the object differ from
    /// those surely off it, for each place anew. As its result is a linear function of
    /// the picture, a small one is enough to find it. A guided filter then takes out
    /// the grain, and joins what is left of strands.
    /// Or, with `hair`, a network goes over the result.
    fn object_matte(&mut self, mask: u32, hair: bool) -> TexId {
        let picture = self.framed();
        let size = self.size();
        let f = self.on_map(MASK_SIZE);
        // Lengths go with the cells, so that the framing does not change the matte.
        let cell = (f[0] * f[4] - f[1] * f[3]).abs().max(1e-12).sqrt().recip();
        let far = (OBJECT_FAR * cell).max(1.0);
        let block = (far / 5.0).floor().clamp(1.0, 32.0) as u32;
        let small = size.map(|s| s.div_ceil(block));
        let u = [mask, block];
        let [x, y] = [0, 1].map(|i| size[i] as f32 / small[i] as f32);
        let on_small = [f[0] * x, f[1] * y, f[2], f[3] * x, f[4] * y, f[5]];
        let colors = match block {
            1 => picture,
            _ => self.pass(Op::Down, &[picture], small, &[block], &[]),
        };
        let within = self.pass(Op::Object, &[colors], small, &u, &on_small);
        let near = (OBJECT_NEAR * cell / block as f32).max(0.3);
        let within = self.average(within, near);
        let sides = self.pass(Op::ObjectSides, &[colors, within], small, &u, &on_small);
        let sigma = (far / block as f32).min(32.0);
        let [on, off, squares, mixed] = [4, 5, 6, 7].map(|what| self.mean_of(sides, sigma, what));
        let squares = self.pass(Op::ObjectKey, &[squares, within], small, &[], &[]);
        let means = [on, off, squares, mixed];
        let fit = self.pass(Op::ObjectSolve, &means, small, &u, &on_small);
        let k = self.pass(Op::ObjectFit, &[picture, fit], size, &[], &f);

        let sigma = (OBJECT_JOIN * cell).max(0.6);
        let (small, sigma, means) = self.guide_means(picture, k, sigma);
        let fit = self.pass(Op::FilterSolve, &means, small, &[3], &[OBJECT_NOISE]);
        let fit = self.average(fit, sigma);
        let k = self.pass(Op::ObjectFit, &[picture, fit], size, &[], &f);
        if !hair {
            return k;
        }
        let outline = &self.params[mask as usize..][..MASK_SIZE * MASK_SIZE];
        let tiles = edges::near(outline, size.map(|n| n as usize), cell, |x, y| {
            let row = |i: usize| f[i] * x + f[i + 1] * y + f[i + 2];
            [row(0), row(3)]
        });
        self.edges.push(tiles);
        let u = [self.edges.len() as u32 - 1];
        let fine = self.pass(Op::Edges, &[picture, within, k], size, &u, &[]);
        // Hair holds on to the object. Lines that do not belong to something else.
        let block = (1.33 * cell).round().clamp(1.0, 64.0) as u32;
        let small = size.map(|n| n.div_ceil(block));
        let mut grid = self.pass(Op::StrandGrid, &[k, fine], small, &[block], &[]);
        for _ in 0..8 {
            grid = self.pass(Op::StrandReach, &[grid], small, &[16], &[]);
        }
        self.pass(Op::StrandKeep, &[k, fine, grid], size, &[], &[])
    }

    /// The key of an object: its outline, times a linked key if there is one.
    fn object_key(&mut self, o: &ObjectMask, linked: Option<TexId>) -> TexId {
        let mask = self.rq.masks.mask(&o.mask, self.frame);
        let Some(mask) = mask else {
            return self.no_key();
        };
        let at = self.params.len();
        self.params.extend(mask.values());
        let k = self.object_matte(at as u32, o.hair);
        let k = self.refine_matte(k, o.shrink_grow, o.blur);
        let k = self.fit_to_source(k, o.post_filter);
        self.key_of(k, o.invert, linked)
    }

    /// Leaves the picture as it is.
    fn no_key(&mut self) -> TexId {
        let picture = self.base;
        let k = self.pass(
            Op::DepthRange,
            &[picture],
            self.size(),
            &[],
            &[f32::MAX, 1.0],
        );
        self.key_of(k, false, None)
    }

    fn key_of(&mut self, k: TexId, invert: bool, linked: Option<TexId>) -> TexId {
        let u = [invert as u32, linked.is_some() as u32];
        let inputs = [linked.unwrap_or(self.base), k];
        self.pass(Op::ObjectKey, &inputs, self.size(), &u, &[])
    }

    /// Distance of the samples in step `i` of a filter for noise, which has the size
    /// of the source's pixels. Smaller pictures have averaged away what the first
    /// steps are for.
    fn spacing(&self, i: u32) -> Option<u32> {
        let pixels = (1 << i) as f64 * self.scale();
        (pixels > 0.7).then(|| pixels.round().max(1.0) as u32)
    }

    /// Take away what lies between fine texture and large shapes in size.
    fn smooth_skin(&mut self, s: &SkinSmoothing, picture: TexId) -> TexId {
        // A smoothing step reaches as far as all before it together, so the result
        // after some is as soft as a blur by that many powers of two.
        let steps = |size: f32| (self.pixels(size) * 1.7).max(1.0).log2();
        let (fine, all) = (steps(s.size * 0.15).max(1.0), steps(s.size));
        if all <= fine {
            return picture;
        }
        let mut stages = vec![picture];
        for i in 0..all.ceil() as i32 {
            // Coarser steps see less of a blemish, but as much of an edge.
            let coarse = i as f32 + (1080.0 / self.size()[1] as f32).log2();
            let t = BLEMISH.map(|t| t * 0.85f32.powf(coarse));
            let f = [t[0], t[1], 1.0];
            let last = stages[i as usize];
            stages.push(self.pass(Op::Atrous, &[last], self.size(), &[1 << i], &f));
        }
        // Between two steps lies a mix of them, so that every size of the picture
        // gives the same look.
        let mut at = |step: f32| {
            let (below, part) = (stages[step as usize], step.fract());
            if part < 0.01 {
                return below;
            }
            let above = stages[step as usize + 1];
            self.pass(Op::Lerp, &[below, above], self.size(), &[], &[part])
        };
        let (even, now) = (at(fine), at(all));
        // Smoothing makes edges steeper, since what lies between two sides joins one.
        let edges = self.find_edges(picture, self.pixels(s.size * SKIN_EDGE[0]), SKIN_EDGE[1]);
        let f = [s.amount.min(1.0), s.texture.clamp(0.0, 1.0)];
        self.pass(
            Op::Retouch,
            &[picture, even, now, edges],
            self.size(),
            &[],
            &f,
        )
    }

    /// After He, Sun and Tang, "Single Image Haze Removal Using Dark Channel Prior":
    /// without haze, something nearby is nearly always dark in one channel. What
    /// light is left there is haze.
    fn dehaze(&mut self, block: usize, picture: TexId, d: &Dehaze) -> TexId {
        let amount = d.amount.clamp(-1.0, 1.0);
        let u = [block as u32];
        let size = self.size();
        let linear = self.pass(Op::GlowExtract, &[picture], size, &u, &[0.0]);
        // Always about the same number of rows, since the darkest value nearby
        // depends on how fine a picture is.
        const ROWS: u32 = 360;
        let factor = (size[1] / ROWS).clamp(1, 32);
        let mut small = size.map(|s| s.div_ceil(factor));
        let mut linear = match factor {
            1 => linear,
            _ => self.pass(Op::Down, &[linear], small, &[factor], &[]),
        };
        if small[1] > ROWS {
            let f = Sizing::default().placement(small, [small[0] * ROWS / small[1], ROWS]);
            small = [(small[0] * ROWS / small[1]).max(1), ROWS];
            linear = self.pass(Op::Resample, &[linear], small, &[], &f);
        }
        let most = small[0].max(small[1]).div_ceil(48).clamp(1, 32);
        let tiny_size = small.map(|s| s.div_ceil(most));
        let tiny = self.pass(Op::Down, &[linear], tiny_size, &[most], &[]);
        let reach = (tiny_size[0].max(tiny_size[1]) as f32 * 0.14)
            .round()
            .max(1.0);
        let area = self.pass(Op::HazeArea, &[tiny], tiny_size, &[reach as u32], &[]);
        let picked = d.color != [0.0; 3];
        let haze = self.pass(Op::HazeLight, &[area], [1, 1], &[picked as u32], &d.color);
        let dark = self.pass(Op::HazeDark, &[linear, haze], small, &[], &[]);
        let sigma = small[1] as f32 * 0.03;
        let reach = (sigma * 0.5).round().max(1.0);
        let mut low = dark;
        for turn in 0..2 {
            low = self.pass(Op::Morph, &[low], small, &[turn, reach as u32], &[-1.0]);
        }
        let both = self.pass(Op::HazePack, &[dark, low], small, &[], &[]);
        let mean = self.average(both, sigma);
        let fit = self.pass(Op::HazeSolve, &[mean], small, &[], &[1e-4]);
        let fit = self.average(fit, sigma);
        self.pass(Op::Dehaze, &[picture, fit, haze], size, &u, &[amount])
    }

    /// The light that rays bring to each pixel.
    fn rays(&mut self, c: &Corrector, block: u32, picture: TexId, key: Option<TexId>) -> TexId {
        let r = &c.rays;
        let place = self.light_place(c, r.follow_window, r.position);
        const ROWS: u32 = 1080;
        let full = self.size();
        let parallel = r.parallel as u32;
        let angle = r.angle.to_radians();
        let way = [-angle.sin(), angle.cos()];
        let origin = |size: [u32; 2]| [0, 1].map(|i| place[i] * size[i] as f32);
        let [x, y] = origin(full);
        let beams = (1.0 / r.shimmer_size.max(5e-4)).round();
        let time = self.rays_time(r);
        let f = [
            0.18 * r.threshold.exp2(),
            x,
            y,
            r.shimmer.clamp(0.0, 1.0),
            beams,
            time,
            way[0],
            way[1],
        ];
        let u = [block, key.is_some() as u32, parallel];
        let mut light = self.pass(
            Op::RaysLight,
            &[picture, key.unwrap_or(picture)],
            full,
            &u,
            &f,
        );
        let factor = full[1].div_ceil(ROWS);
        let small = full.map(|s| s.div_ceil(factor));
        if factor > 1 {
            light = self.pass(Op::Down, &[light], small, &[factor], &[]);
        }
        let length = (r.length * small[1] as f32).max(1.0);
        let [x, y] = origin(small);
        let f = [length, x, y, way[0], way[1], r.fade.clamp(0.0, 1.0)];
        light = self.average_along(light, r.parallel, &f);
        let sigma = r.soften * small[1] as f32;
        if sigma > 0.3 {
            light = self.blur(light, [sigma; 3]);
        }
        light
    }

    /// The light of reflections of bright places.
    fn reflections(
        &mut self,
        l: &Reflections,
        block: u32,
        picture: TexId,
        key: Option<TexId>,
    ) -> Option<TexId> {
        // The widest blur in pixels; wider ones work on a smaller picture.
        const DISC: f32 = 8.0;
        let light = self.bright(l.threshold, block, picture, key);
        let small = self.textures[light];
        let height = small[1] as f32;
        let mut sizes: HashMap<u32, TexId> = HashMap::from([(1, light)]);
        let mut sum = None;
        for e in l.elements.iter().take(Reflections::MAX_ELEMENTS) {
            // So close to the middle it would be a dot.
            if e.brightness <= 0.0 || e.position.abs() < 0.02 {
                continue;
            }
            let blur = (e.blur * l.defocus).max(0.0) * height;
            let widest = if e.soft { 2.0 * MAX_SIGMA } else { DISC };
            let factor = (blur / widest).ceil().max(1.0) as u32;
            let size = small.map(|s| s.div_ceil(factor));
            // A reflection that is much smaller than the picture must not miss lights.
            let shrunk = factor as f32 / e.position.abs() / l.anamorphic.clamp(0.2, 1.0);
            let level = shrunk.round().clamp(1.0, 64.0) as u32;
            let from = match sizes.get(&level) {
                Some(&from) => from,
                None => {
                    let to = small.map(|s| s.div_ceil(level));
                    let from = self.pass(Op::Down, &[light], to, &[level], &[]);
                    sizes.insert(level, from);
                    from
                }
            };
            let radius = blur / factor as f32;
            let [x, y] = l.center;
            let f = [x, y, e.position, l.anamorphic, e.rainbow, radius];
            let mut t = self.pass(Op::Reflect, &[from], size, &[], &f);
            if e.soft {
                // A disc is as wide as this, by its variance.
                t = self.blur(t, [radius / 2.0; 3]);
            } else if radius >= 0.5 {
                let wide = l.anamorphic.clamp(0.4, 2.5).sqrt();
                let shape = LensBlur {
                    blades: l.blades,
                    ..LensBlur::default()
                };
                let reach = (radius * wide.max(1.0 / wide)).ceil() as u32;
                let turn = l.rotation.to_radians();
                let f = [disc_light(&shape), 0.0, turn, wide, 0.0, 0.0];
                t = self.pass(Op::LensBlur, &[t], size, &[0, reach, l.blades], &f);
            }
            if e.stretch > 0.0 {
                let length = e.stretch * self.textures[t][1] as f32;
                let sides = [-1.0, 1.0].map(|way| self.along(t, length, e.fade, way));
                t = self.pass(Op::Lerp, &sides, self.textures[t], &[], &[0.5]);
            }
            let color = e.color.map(|c| c.max(0.0) * e.brightness);
            let inputs = [t, sum.unwrap_or(t)];
            let u = [sum.is_some() as u32];
            sum = Some(self.pass(Op::AddLight, &inputs, small, &u, &color));
        }
        sum
    }

    /// A picture drawn out to the left (-1) or right (1).
    fn along(&mut self, picture: TexId, length: f32, fade: f32, way: f32) -> TexId {
        let f = [length.max(1.0), 0.0, 0.0, way, 0.0, fade.clamp(0.0, 1.0)];
        self.average_along(picture, true, &f)
    }

    /// Averages along rays, whose length comes first in `f`, see [`Op::Rays`].
    fn average_along(&mut self, picture: TexId, parallel: bool, f: &[f32; 6]) -> TexId {
        const LAST: f32 = 24.0;
        let samples = (f[0] / LAST).sqrt().ceil().max(2.0) as u32;
        let size = self.textures[picture];
        let mut along = |step, inputs: &[TexId]| {
            let u = [samples, step, parallel as u32];
            self.pass(Op::Rays, inputs, size, &u, f)
        };
        let short = along(0, &[picture]);
        let (middle, start) = (along(1, &[short]), along(2, &[short]));
        along(3, &[middle, start])
    }

    /// What is brighter than a threshold in stops above mid grey, in linear light and
    /// with no more than 1080 rows.
    fn bright(&mut self, threshold: f32, block: u32, picture: TexId, key: Option<TexId>) -> TexId {
        const ROWS: u32 = 1080;
        let full = self.size();
        let f = [0.18 * threshold.exp2(), 0.0, 0.0, 0.0, 1.0];
        let inputs = [picture, key.unwrap_or(picture)];
        let u = [block, key.is_some() as u32];
        let light = self.pass(Op::RaysLight, &inputs, full, &u, &f);
        let factor = full[1].div_ceil(ROWS);
        if factor == 1 {
            return light;
        }
        let small = full.map(|s| s.div_ceil(factor));
        self.pass(Op::Down, &[light], small, &[factor], &[])
    }

    /// The light of the stars around bright places.
    fn stars(&mut self, s: &Starburst, block: u32, picture: TexId, key: Option<TexId>) -> TexId {
        let mut light = self.bright(s.threshold, block, picture, key);
        let small = self.textures[light];
        // Wide enough that no light comes back in on the other side.
        let radius = (s.length * small[1] as f32).max(2.0);
        let reach = radius.ceil() as u32;
        let steps = small.map(|n| fourier_steps((n + reach).max(2 * reach + 1)));
        let grid = [0, 1].map(|i| steps[i].iter().product());
        // Graphics cards are not exact enough at these.
        let turns = grid.map(|n: u32| {
            let at = self.params.len() as u32;
            let turn = |i| std::f64::consts::TAU * f64::from(i) / f64::from(n);
            let pairs = (0..n).map(|i| turn(i).sin_cos());
            self.params
                .extend(pairs.flat_map(|(s, c)| [c as f32, s as f32]));
            at
        });
        let steps = [0, 1].map(|i| (turns[i], steps[i].as_slice()));

        let (edges, waves) = (iris(s), wavelengths(s.rainbow));
        let at = [edges.len() / 4, WAVES].map(|n| n as u32);
        let (first, area) = (self.params.len(), outline_area(&edges));
        self.params.extend(edges);
        let second = self.params.len();
        self.params.extend(waves.as_flattened());
        let u = [first as u32, at[0], second as u32, at[1]];
        // Less than two pixels could not show its rings.
        let width = (s.width * small[1] as f32).max(2.0);
        let f = [
            std::f32::consts::TAU / width,
            area,
            1.0 - 0.85 * s.faint,
            radius,
        ];
        let mut all = DefaultHasher::new();
        let numbers = self.params[first..].iter().chain(&f).map(|v| v.to_bits());
        (grid, numbers.collect::<Vec<_>>()).hash(&mut all);
        let begin = self.passes.len();
        let mut pattern = self.pass(Op::StarPattern, &[light], grid, &u, &f);
        pattern = self.fourier(pattern, 0, steps[0], false, grid);
        pattern = self.fourier(pattern, 1, steps[1], false, grid);
        self.kept.push(Kept {
            texture: pattern,
            key: all.finish(),
            passes: begin..self.passes.len(),
        });
        // Rows below the picture are empty, and need no work along them.
        let rows = [grid[0], small[1]];
        light = self.fourier(light, 0, steps[0], false, rows);
        light = self.fourier(light, 1, steps[1], false, grid);
        light = self.pass(Op::StarTimes, &[light, pattern], grid, &[], &[]);
        light = self.fourier(light, 1, steps[1], true, rows);
        self.fourier(light, 0, steps[0], true, small)
    }

    /// A whole transform along an axis. Only the last step may leave results out.
    fn fourier(
        &mut self,
        mut t: TexId,
        axis: u32,
        (turns, steps): (u32, &[u32]),
        back: bool,
        size: [u32; 2],
    ) -> TexId {
        let length = steps.iter().product::<u32>();
        let mut before = 1;
        for (i, &radix) in steps.iter().enumerate() {
            let mut size = size;
            if i + 1 < steps.len() {
                size[axis as usize] = length;
            }
            let real = !back && axis == 0 && i == 0;
            let (back, real) = (back as u32, real as u32);
            let u = [axis, radix, before, length, back, real, turns];
            t = self.pass(Op::Fourier, &[t], size, &u, &[]);
            before *= radix;
        }
        t
    }

    /// Where a light is: the middle of the first window at this frame, or `place`.
    fn light_place(&self, c: &Corrector, follow: bool, place: [f32; 2]) -> [f32; 2] {
        let window = c.windows.iter().find(|w| w.enabled).filter(|_| follow);
        window.map_or(place, |w| w.placed(self.frame).center)
    }

    fn prism(&mut self, t: &Prism, block: u32, picture: TexId) -> TexId {
        let size = self.size();
        let mut base = picture;
        if t.blur > 0.0 {
            let soft = self.blur(base, [self.pixels(t.blur); 3]);
            base = self.upsample(soft);
        }
        let [w, h] = size.map(|n| n as f32);
        let center = [t.center[0] * w, t.center[1] * h];
        let far = center[0].abs().max((w - center[0]).abs());
        let far = far.hypot(center[1].abs().max((h - center[1]).abs()));
        let distance = t.distance.clamp(-0.2, 0.2);
        let smear = distance.abs() * t.smear.clamp(0.0, 1.0);
        // Far from the center, samples are at most three pixels apart.
        let count = ((2.0 * smear * far / 3.0).ceil() as u32).clamp(1, 64);
        let f = [center[0], center[1], distance, smear];
        self.pass(Op::Prism, &[base], size, &[block, count], &f)
    }

    fn gate(&mut self, t: &Gate, block: u32, picture: TexId) -> TexId {
        let size = self.size();
        let source = self.rq.source_size;
        let ratio = match t.ratio > 0.0 {
            true => t.ratio,
            false => source[0] as f32 / source[1].max(1) as f32,
        };
        let mut behind = picture;
        let mut fade = 1.0;
        if t.fill == GateFill::Picture {
            fade = t.fade.clamp(0.0, 1.0);
            let half = super::gate::opening(size, ratio);
            let larger = [0, 1].map(|i| size[i] as f32 * 0.5 / half[i].max(0.5));
            let f = [larger[0].max(larger[1]), half[0], half[1]];
            behind = self.pass(Op::GateFill, &[picture], size, &[], &f);
            let soft = self.blur(behind, [self.pixels(t.blur); 3]);
            behind = self.upsample(soft);
        }
        let soft = self.pixels(t.soft);
        let [w, h, radius] = super::gate::seen(t, size, ratio, soft);
        let (up, right) = t.shadow_angle.to_radians().sin_cos();
        let away = self.pixels(t.shadow_distance);
        let at = self.block(13);
        let [red, green, blue] = t.color;
        let values = [
            w,
            h,
            radius,
            soft,
            t.scale.clamp(0.05, 1.0),
            fade,
            t.shadow.clamp(0.0, 1.0),
            right * away,
            -up * away,
            2.0 * self.pixels(t.shadow_blur),
            red,
            green,
            blue,
        ];
        self.put(at, &values);
        self.pass(Op::Gate, &[picture, behind], size, &[block, at as u32], &[])
    }

    fn stylize(&mut self, t: &Stylize, space: ColorSpace, picture: TexId) -> TexId {
        let mut size = self.pixels(t.size).max(0.5);
        let mut base = picture;
        if matches!(t.kind, StylizeKind::Paint | StylizeKind::Watercolor) {
            // A large brush takes fewer samples than it has pixels.
            let most = super::stylize::BRUSH;
            let step = (size / most as f32).ceil().max(1.0);
            let reach = (size / step).round().max(1.0);
            if step > 1.0 {
                base = self.blur(base, [0.5 * step; 3]);
            }
            let u = [reach as u32, step as u32];
            base = self.pass(Op::Paint, &[base], self.size(), &u, &[]);
            // Outlines are thinner than the brush.
            size *= 0.3;
        }
        let soft = self.blur(base, [0.6 * size; 3]);
        let signal = |v| space.transfer.encode(v);
        let kind = StylizeKind::ALL.iter().position(|k| *k == t.kind);
        let u = [kind.unwrap_or(0) as u32, t.colored as u32, t.steps.min(64)];
        let f = [
            t.amount,
            size,
            t.strength.clamp(0.0, 1.0),
            t.outline,
            t.angle.to_radians(),
            signal(0.0),
            signal(0.18),
            signal(0.9),
        ];
        self.pass(Op::Stylize, &[picture, base, soft], self.size(), &u, &f)
    }

    fn compress(&mut self, t: &Compression, space: ColorSpace, picture: TexId) -> TexId {
        let whole = self.size();
        let f = [0.0, 1.0].map(|v| space.transfer.encode(v));
        let table = super::jpeg::tables(t.quality);
        let at = self.block(table.len());
        self.put(at, &table);
        let size = super::jpeg::samples(t, whole);
        let small = if size == whole {
            picture
        } else {
            let factor = whole[0].div_ceil(size[0]).max(whole[1].div_ceil(size[1]));
            self.pass(Op::Down, &[picture], size, &[factor.min(32)], &[])
        };
        let half = size.map(|s| s / 2);
        let color = self.pass(Op::Down, &[small], half, &[2], &[]);
        let [light, color] = [(small, size), (color, half)].map(|(tex, size)| {
            let rows = self.pass(Op::JpegWaves, &[tex], size, &[0, 0, 1], &f);
            let waves = self.pass(Op::JpegWaves, &[rows], size, &[1, 0, 0], &f);
            let rounded = self.pass(Op::JpegRound, &[waves], size, &[at as u32], &[]);
            let rows = self.pass(Op::JpegWaves, &[rounded], size, &[1, 1, 0], &f);
            self.pass(Op::JpegWaves, &[rows], size, &[0, 1, 0], &f)
        });
        self.pass(Op::JpegJoin, &[picture, light, color], whole, &[], &f)
    }

    fn television(&mut self, t: &Television, space: ColorSpace, picture: TexId) -> TexId {
        let size = self.size();
        let (u, f) = super::tv::bands(t, size[1] as f32);
        let band = self.pass(Op::TvBand, &[picture], size, &u, &f);
        let [black, white] = [0.0, 0.9].map(|v| space.transfer.encode(v));
        let sheet = super::tv::sheet(t, self.frame, black, white);
        let at = self.block(sheet.len());
        self.put(at, &sheet);
        self.pass(Op::Tv, &[band], size, &[at as u32], &[])
    }

    fn distort(&mut self, c: &Corrector, picture: TexId) -> TexId {
        let t = &c.distort;
        let [w, h] = self.size().map(|s| s as f32);
        let wide = w / h;
        let center = self.light_place(c, t.follow_window, t.center);
        let sheet = super::distort::sheet(t, wide);
        let at = self.block(sheet.len());
        self.put(at, &sheet);
        let index = |found: Option<usize>| found.unwrap_or(0) as u32;
        let u = [
            index(DistortKind::ALL.iter().position(|k| *k == t.kind)),
            index(DistortEdge::ALL.iter().position(|e| *e == t.edge)),
            t.parts.clamp(2, 64),
            at as u32,
            sheet.len() as u32,
            index(RippleShape::ALL.iter().position(|s| *s == t.shape)),
            self.rq.timeline.transfer.encode(1.0).to_bits(),
        ];
        let f = [
            center[0] * wide,
            center[1],
            t.amount,
            t.size.max(0.01),
            t.angle.to_radians(),
            t.length.max(0.005),
            (t.phase + t.speed * self.frame as f32 / 100.0).rem_euclid(1.0),
            t.shine.clamp(0.0, 1.0),
        ];
        self.pass(Op::Distort, &[picture], self.size(), &u, &f)
    }

    fn flare(&mut self, c: &Corrector, block: u32, to: TexId, light: TexId, done: bool) -> TexId {
        use super::block::{flare, ghost};
        let f = &c.flare;
        let size = self.size();
        let [w, h] = size.map(|s| s as f32);
        let place = self.light_place(c, f.follow_window, f.position);
        let at = [place[0] * w, place[1] * h];
        let way = [f.center[0] * w - at[0], f.center[1] * h - at[1]];
        let far = way[0].hypot(way[1]).max(1e-3);
        let count = f.ghosts.len().min(Flare::MAX_GHOSTS);
        let list = self.block(flare::LEN + count * ghost::LEN);
        let blades = f.blades.clamp(3, 18);
        let rays = if blades.is_multiple_of(2) {
            blades
        } else {
            2 * blades
        };
        for (i, v) in [
            (flare::PLACE, &at[..]),
            (flare::WAY, &way.map(|v| v / far)),
            (flare::COLOR, &f.color.map(|v| v * f.amount)),
            (flare::GLARE, &[f.glare]),
            (flare::SPOT, &[f.spot, (f.spot_size * f.size * h).max(0.5)]),
            (flare::STAR, &[f.star, (f.star_size * f.size * h).max(1.0)]),
            (flare::RAYS, &[rays as f32, f.uneven.clamp(0.0, 1.0)]),
            (flare::BLADES, &[blades as f32, f.rotation.to_radians()]),
            (
                flare::STREAK,
                &f.streak_color.map(|v| v * f.streak * f.amount),
            ),
            (flare::STREAK_SIZE, &[(f.streak_size * f.size * h).max(1.0)]),
            (flare::STRETCH, &[f.stretch.clamp(0.2, 5.0)]),
            (flare::COUNT, &[count as f32]),
        ] {
            self.put(list + i, v);
        }
        for (i, g) in f.ghosts.iter().take(count).enumerate() {
            let at = [0, 1].map(|i| at[i] + way[i] * g.position);
            let values = [
                g.shape as u32 as f32,
                at[0],
                at[1],
                (g.size * f.size * h).max(0.5),
                g.color[0],
                g.color[1],
                g.color[2],
                g.middle,
                g.edge,
                g.softness,
                g.rainbow,
                g.cut,
            ];
            self.put(list + flare::LEN + i * ghost::LEN, &values);
        }
        let mut inputs = vec![to];
        if f.from_light {
            let linear = self.pass(Op::GlowExtract, &[light], size, &[block], &[0.0]);
            let factor = size[1].div_ceil(48);
            let small = size.map(|s| s.div_ceil(factor));
            inputs.push(self.pass(Op::Down, &[linear], small, &[factor], &[]));
        }
        let u = [block, done as u32, list as u32, f.from_light as u32];
        self.pass(Op::Flare, &inputs, size, &u, &[])
    }

    fn rays_time(&self, r: &Rays) -> f32 {
        self.frame as f32 / 24.0 * r.speed
    }

    fn add_rays(&mut self, r: &Rays, block: u32, to: TexId, light: TexId, done: bool) -> TexId {
        let [red, green, blue] = r.tint.map(|t| t.max(0.0) * r.amount);
        let clouds = r.haze_size.max(0.01) * self.size()[1] as f32;
        let time = self.rays_time(r);
        let f = [red, green, blue, r.haze.clamp(0.0, 1.0), clouds, time];
        self.pass(
            Op::RaysAdd,
            &[to, light],
            self.size(),
            &[block, done as u32],
            &f,
        )
    }

    /// Add light to a picture, which is in the timeline's encoding if it is `done`.
    fn add_light(
        &mut self,
        tint: [f32; 3],
        amount: f32,
        block: u32,
        to: TexId,
        light: TexId,
        done: bool,
    ) -> TexId {
        let [red, green, blue] = tint.map(|t| t.max(0.0) * amount);
        let f = [red, green, blue, 0.0, 1.0, 0.0];
        let u = [block, done as u32];
        self.pass(Op::RaysAdd, &[to, light], self.size(), &u, &f)
    }

    /// Cover what a key in alpha selects. Between a patch and what is around it lies a
    /// difference; its values at the edge are carried inward by Laplace's equation, which
    /// hides the seam. (Perez, Gangnet and Blake, "Poisson Image Editing".)
    fn patch(&mut self, p: &Patch, picture: TexId, key: TexId) -> TexId {
        // Coarse enough that grain at the edge does not make streaks.
        const ROWS: u32 = 540;
        const STEPS: usize = 6;
        let size = self.size();
        let smooth = (p.fill == PatchFill::Smooth) as u32;
        let away = [0, 1].map(|i| (p.source[i] * size[i] as f32).round());
        let even = if p.fill == PatchFill::Clone {
            picture
        } else {
            let factor = size[1].div_ceil(ROWS);
            let mut small = size.map(|s| s.div_ceil(factor));
            let u = [smooth, factor];
            let mut levels = vec![self.pass(Op::PatchGap, &[picture, key], small, &u, &away)];
            while small != [1, 1] {
                small = small.map(|s| s.div_ceil(2));
                let last = levels[levels.len() - 1];
                levels.push(self.pass(Op::Down, &[last], small, &[2], &[]));
            }
            // From coarse to fine, each size only has to add its details.
            let mut even = None;
            for level in levels.into_iter().rev() {
                let size = self.textures[level];
                let steps = if even.is_some() { STEPS } else { 1 };
                for _ in 0..steps {
                    let u = [even.is_none() as u32];
                    let inputs = [level, even.unwrap_or(level)];
                    even = Some(self.pass(Op::PatchRelax, &inputs, size, &u, &[]));
                }
            }
            even.expect("there is a level")
        };
        let u = [smooth, (even != picture) as u32];
        self.pass(Op::PatchFill, &[picture, key, even], size, &u, &away)
    }

    fn lens_blur(&mut self, c: &Corrector, block: usize, picture: TexId) -> TexId {
        let l = &c.lens_blur;
        let radius = self.pixels(l.radius);
        if radius < 0.5 {
            return picture;
        }
        let (mut focus, mut sharp) = (l.focus, l.sharp);
        let depth = if l.by_depth {
            let Some(depth) = self.depth() else {
                return picture;
            };
            Some(self.moved(&c.sizing, depth))
        } else if l.tilt {
            (focus, sharp) = (0.0, 0.0);
            Some(self.tilted(l, picture))
        } else {
            None
        };
        let factor = (radius / LARGEST_DISC).ceil().max(1.0) as u32;
        let size = self.size();
        let small = size.map(|s| s.div_ceil(factor));
        let u = [block as u32, factor, depth.is_some() as u32];
        let f = [radius / factor as f32, focus, sharp, l.highlights];
        let near = depth.unwrap_or(picture);
        let light = self.pass(Op::LensPrepare, &[picture, near], small, &u, &f);
        let wide = 1.0 / l.oval.clamp(0.4, 2.5).sqrt();
        let reach = (f[0] * wide.max(1.0 / wide)).ceil() as u32;
        let shape = [
            disc_light(l),
            l.curvature,
            l.rotation.to_radians(),
            wide,
            l.rim,
            l.mirror,
            l.highlights,
        ];
        let mut gather = |front| {
            let u = [front, reach, l.blades];
            self.pass(Op::LensBlur, &[light], small, &u, &shape)
        };
        let rest = gather(0);
        let mut all = vec![picture, rest];
        if let Some(depth) = depth {
            all.extend([depth, gather(1)]);
        }
        self.pass(Op::LensApply, &all, size, &u, &f)
    }

    /// The depth of a plane that a tilted lens is focused on: 0 in the sharp band, and
    /// half a range of depths away where the blur is full. What is below the line is near.
    fn tilted(&mut self, l: &LensBlur, picture: TexId) -> TexId {
        let [width, height] = self.size().map(|s| s as f32);
        let (sin, cos) = l.tilt_angle.to_radians().sin_cos();
        let [x, y] = l.tilt_center;
        let down = [-sin / height, cos / height];
        let start = x * width * down[0] + y * height * down[1];
        let [above, below] = l.tilt_fade.map(|f| f.max(1e-4));
        let f = [down[0], down[1], start, l.tilt_sharp, above, below];
        self.pass(Op::Tilt, &[picture], self.size(), &[], &f)
    }

    /// The movement is split into as many steps as it has pixels. Averages of a few far
    /// steps, and then of a few nearer ones, need far fewer samples than all at once.
    fn sweep(&mut self, m: &CameraBlur, [cx, cy]: [f32; 2], block: u32, picture: TexId) -> TexId {
        const MOST: f32 = 12.0;
        let size = self.size();
        let [width, height] = size.map(|s| s as f32);
        let (x, y) = (cx * width, cy * height);
        // In one moment, the picture moves by this, grows by this factor and turns.
        let (sin, cos) = m.angle.to_radians().sin_cos();
        let shift = [cos, -sin].map(|v| v * m.length * height);
        let (grow, turn) = ((1.0 + m.zoom.max(-0.95)).ln(), m.roll.to_radians());

        let corner = [0.0, width].map(|a| [0.0, height].map(|b| (a - x).hypot(b - y)));
        let far = corner.as_flattened().iter().copied().fold(0.0, f32::max);
        let path = m.length * height + grow.hypot(turn) * far * grow.abs().exp();
        let passes = (1..3)
            .find(|&p| path.powf(1.0 / p as f32) <= MOST)
            .unwrap_or(3);
        let n = path.powf(1.0 / passes as f32).ceil().clamp(2.0, 16.0) as u32;
        let step = 1.0 / (n.pow(passes) as f32);

        // Without a blur this only turns the picture into light.
        let u = [block, 1, 0];
        let mut t = self.pass(Op::LensPrepare, &[picture, picture], size, &u, &[0.0; 4]);
        // Two movements by half of it, one after the other, are slow at both ends.
        let times = if m.soft { 2 } else { 1 };
        for _ in 0..times {
            let part = 1.0 / times as f32;
            let first = if m.from_here { 0.0 } else { -0.5 } + step / 2.0;
            // Long steps first: the mirror image beyond the edges is right only for a
            // picture that is still sharp.
            for pass in (0..passes).rev() {
                let each = step * n.pow(pass) as f32 * part;
                let start = if pass + 1 == passes {
                    first * part
                } else {
                    0.0
                };
                let f = [x, y, shift[0], shift[1], grow, turn, start, each];
                t = self.pass(Op::Sweep, &[t], size, &[n], &f);
            }
        }
        self.pass(Op::GlowAdd, &[picture, t], size, &[block], &[1.0; 4])
    }

    fn mosaic(&mut self, m: &Mosaic, block: u32, picture: TexId) -> TexId {
        // Samples of a cell in a row.
        const SAMPLES: f32 = 16.0;
        let size = self.size();
        let cell = (m.size * size[1] as f32).max(1.0);
        let (kind, row) = match m.cells {
            MosaicCells::Squares => (0, cell),
            MosaicCells::Hexagons => (1, cell * 0.75f32.sqrt()),
        };
        let u = [block, 1, 0];
        let light = self.pass(Op::LensPrepare, &[picture, picture], size, &u, &[0.0; 4]);
        let factor = (cell / SAMPLES).floor().max(1.0) as u32;
        let mut small = light;
        if factor > 1 {
            let to = size.map(|s| s.div_ceil(factor));
            small = self.pass(Op::Down, &[light], to, &[factor], &[]);
        }
        // One cell lies in the middle of the picture.
        let around = [size[0] as f32 / cell, size[1] as f32 / row];
        let grid = around.map(|n| (n / 2.0).ceil() as u32 * 2 + 3);
        let f = [cell, row, size[0] as f32, size[1] as f32];
        let cells = self.pass(Op::MosaicCells, &[small], grid, &[kind], &f);
        let shown = self.pass(Op::Mosaic, &[cells], size, &[kind], &f);
        self.pass(Op::GlowAdd, &[picture, shown], size, &[block], &[1.0; 4])
    }

    /// How near everything in the framed picture is, if that is known.
    fn depth(&mut self) -> Option<TexId> {
        let depth = self.rq.masks.depth(self.frame)?;
        let at = self.params.len();
        self.params.extend(depth.values());
        let (guides, f) = self.guides(DEPTH_SIZE);
        Some(self.pass(Op::Depth, &guides, self.size(), &[at as u32], &f))
    }

    /// The key of a range of depths, times a linked key if there is one.
    fn depth_key(&mut self, d: &DepthKey, linked: Option<TexId>) -> TexId {
        let Some(depth) = self.depth() else {
            return self.no_key();
        };
        let f = [d.low, d.high, d.low_soft.max(0.0), d.high_soft.max(0.0)];
        let k = self.pass(Op::DepthRange, &[depth], self.size(), &[], &f);
        let k = self.refine_matte(k, d.shrink_grow, d.blur);
        let k = self.fit_to_source(k, d.post_filter);
        self.key_of(k, d.invert, linked)
    }

    /// The key of what stands in front of a screen, times a linked key if there is one,
    /// and the picture without the screen's light.
    fn screen_key(
        &mut self,
        c: &Corrector,
        picture: TexId,
        linked: Option<TexId>,
    ) -> Result<(TexId, TexId), PlanError> {
        let s = &c.screen;
        let plain = Corrector {
            color_space: c.color_space,
            ..Corrector::default()
        };
        let node = self.pack_node(&plain, 0)? as u32;
        let size = self.size();
        let picked = s.color != [0.0; 3];
        let tiny = if picked {
            picture
        } else {
            let linear = self.pass(Op::GlowExtract, &[picture], size, &[node], &[0.0]);
            let most = size[0].max(size[1]).div_ceil(64).max(1);
            let tiny = size.map(|s| s.div_ceil(most));
            self.pass(Op::Down, &[linear], tiny, &[most], &[])
        };
        let color = self.pass(Op::ScreenColor, &[tiny], [1, 1], &[picked as u32], &s.color);
        let mut fine = self.pass(Op::ScreenWeigh, &[picture, color], size, &[node], &[]);
        // Always about as many rows, so that every size of a picture gives the same key.
        const ROWS: u32 = 68;
        let mut factor = (size[1] / ROWS).max(1);
        let mut steps = Vec::new();
        loop {
            let small = self.textures[fine].map(|s| s.div_ceil(factor));
            fine = self.pass(Op::Down, &[fine], small, &[factor], &[]);
            steps.push(fine);
            if small[0].min(small[1]) <= 4 {
                break;
            }
            factor = 2;
        }
        // Some way around everything through which the screen shows.
        let near = steps[2.min(steps.len() - 1)];
        let mut field = steps.pop().expect("there is one");
        while let Some(fine) = steps.pop() {
            field = self.pass(
                Op::ScreenFill,
                &[fine, field],
                self.textures[fine],
                &[],
                &[],
            );
        }
        let f = [s.black, s.white, s.spill, s.spare].map(|v| v.clamp(0.0, 1.0));
        let k = self.pass(Op::ScreenKey, &[picture, field, near], size, &[node, 0], &f);
        let k = self.refine_matte(k, s.shrink_grow, s.blur);
        let key = self.key_of(k, s.invert, linked);
        let clean = match s.spill > 0.0 {
            true => self.pass(Op::ScreenKey, &[picture, field, near], size, &[node, 1], &f),
            false => picture,
        };
        Ok((key, clean))
    }

    fn relight(&mut self, c: &Corrector, picture: TexId) -> TexId {
        let l = &c.relight;
        let Some(depth) = self.depth() else {
            return picture;
        };
        let depth = self.moved(&c.sizing, depth);
        let even = self.pixels(l.smoothness.max(0.0));
        let relief = l.relief.max(0.0);
        let reach = (even * 2.0).max(2.0) as u32;
        let slope = self.pass(Op::Slope, &[depth], self.size(), &[reach], &[relief]);
        let slope = self.blur(slope, [even; 3]);
        let [w, h] = self.size().map(|s| s as f32);
        let at = self.block(light::LEN);
        self.put_transfer(at + light::TF, self.rq.timeline);
        let [x, y] = [l.position[0] * w / h, l.position[1]];
        let z = l.height * relief;
        let from = match l.kind {
            LightKind::Lamp => [x, y, z],
            // Far away, so that it shines the same way everywhere.
            LightKind::Sun => [x - 0.5 * w / h, y - 0.5, (0.5 * l.height).max(0.05)],
        };
        self.put(at + light::FROM, &from);
        let color = l.color.map(|c| c.max(0.0) * l.strength.max(0.0));
        self.put(at + light::COLOR, &color);
        let rest = [
            l.ambient.max(0.0),
            if l.kind == LightKind::Lamp {
                l.reach.max(0.01)
            } else {
                0.0
            },
            l.shine.max(0.0),
        ];
        self.put(at + light::AMBIENT, &rest);
        self.pass(
            Op::Relight,
            &[picture, slope],
            self.size(),
            &[at as u32],
            &[],
        )
    }

    /// A frame of another file. The last one is held.
    fn file_frame(&mut self, file: MatteFile, delay: i32) -> Result<(TexId, MatteInfo), PlanError> {
        let missing = || PlanError::MissingMatte(file.clone());
        let info = *self.rq.mattes.get(&file).ok_or_else(missing)?;
        if info.size.contains(&0) || info.frames == 0 {
            return Err(missing());
        }
        let frame = i64::from(self.frame) - i64::from(delay);
        let frame = frame.clamp(0, i64::from(info.frames) - 1) as u32;
        let same = |s: &&SourceFrame| s.frame == frame && s.matte.as_ref() == Some(&file);
        if let Some(s) = self.sources.iter().find(same) {
            return Ok((s.texture, info));
        }
        let texture = self.texture(info.size);
        self.sources.push(SourceFrame {
            matte: Some(file),
            frame,
            texture,
        });
        Ok((texture, info))
    }

    /// From pixels to where they were before the scene moved, in picture heights from the
    /// middle. It moves with a tracked window or with the camera. `at` is a frame of the
    /// window's track, or a place on the stabilizer's path.
    fn sky_world(&self, c: &Corrector, at: u32) -> Mat3 {
        let [w, h] = self.size().map(|n| n as f64);
        let own = [
            [1.0 / h, 0.0, -0.5 * w / h],
            [0.0, 1.0 / h, -0.5],
            [0.0, 0.0, 1.0],
        ];
        match c.sky.follow {
            SkyFollow::Still => own,
            SkyFollow::Window => {
                let window = c.windows.iter().find(|w| !w.track.is_empty());
                let sample = window.and_then(|w| Some((w, w.track_at(at)?)));
                let Some((window, t)) = sample else {
                    return own;
                };
                let to = |v: [f32; 2]| {
                    let [x, y] = v.map(f64::from);
                    [(x - 0.5) * w / h, y - 0.5]
                };
                let was = to(window.center);
                let now = to([window.center[0] + t.dx, window.center[1] + t.dy]);
                let shift = |[x, y]: [f64; 2]| [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]];
                let back = math::mul(&math::inverse(&t.plane()), &shift(now.map(|v| -v)));
                math::mul(&math::mul(&shift(was), &back), &own)
            }
            SkyFollow::Camera => {
                let pose = self.rq.stabilizer.and_then(|s| {
                    let first = s.path.first()?;
                    Some(first.inverse().then(s.path.get(at as usize)?))
                });
                let Some(pose) = pose else { return own };
                let source = self.rq.source_size;
                let size = source.map(|n| n as f32);
                let whole = |m: [f32; 6]| {
                    let [a, b, x, c, d, y] = m.map(f64::from);
                    [[a, b, x], [c, d, y], [0.0, 0.0, 1.0]]
                };
                let framing = self.framing_at(at as usize);
                let [a, b, x, c, d, y, _] = framing.placement(source, self.size());
                let seen = whole([a, b, x, c, d, y]);
                let back = whole(pose.inverse().matrix(size));
                let [w, h] = size.map(f64::from);
                let middle = [
                    [1.0 / h, 0.0, -0.5 * w / h],
                    [0.0, 1.0 / h, -0.5],
                    [0.0, 0.0, 1.0],
                ];
                math::mul(&middle, &math::mul(&back, &seen))
            }
        }
    }

    /// The part of the sky, turned as `turn` says, that is seen in any frame: its middle
    /// and half its size.
    fn sky_seen(&self, c: &Corrector, turn: &Mat3) -> [[f64; 2]; 2] {
        let track = c.windows.iter().find(|w| !w.track.is_empty());
        let all: Vec<u32> = match c.sky.follow {
            SkyFollow::Still => vec![0],
            SkyFollow::Window => {
                track.map_or(vec![0], |w| w.track.iter().map(|s| s.frame).collect())
            }
            SkyFollow::Camera => {
                let n = self.rq.stabilizer.map_or(1, |s| s.path.len().max(1));
                (0..n as u32).collect()
            }
        };
        let [w, h] = self.size().map(|n| n as f64);
        let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
        for at in all {
            let m = math::mul(turn, &self.sky_world(c, at));
            for [x, y] in [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]] {
                let [u, v, d] = [0, 1, 2].map(|i| m[i][0] * x + m[i][1] * y + m[i][2]);
                // A plane that is seen from its side reaches far away.
                let d = d.max(0.05);
                for (i, v) in [u / d, v / d].into_iter().enumerate() {
                    (low[i], high[i]) = (low[i].min(v), high[i].max(v));
                }
            }
        }
        let of = |f: fn(f64, f64) -> f64| [0, 1].map(|i| f(low[i], high[i]));
        [of(|a, b| 0.5 * (a + b)), of(|a, b| 0.5 * (b - a))]
    }

    /// From pixels to where they are in the sky, in picture heights from its middle. A
    /// picture of a sky reaches as far as `half` from there.
    fn sky_place(&self, c: &Corrector, half: Option<[f64; 2]>) -> Mat3 {
        let [w, h] = self.size().map(|n| n as f64);
        let at = match (c.sky.follow, self.rq.stabilizer) {
            (SkyFollow::Camera, Some(s)) => s.index(self.frame) as u32,
            _ => self.frame,
        };
        let world = self.sky_world(c, at);
        let s = &c.sky;
        let (sin, cos) = f64::from(s.rotation).to_radians().sin_cos();
        let flip = if s.flip { -1.0 } else { 1.0 };
        let turn = [
            [cos * flip, sin * flip, 0.0],
            [-sin, cos, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut k = 1.0 / f64::from(s.zoom.clamp(0.01, 100.0));
        let mut middle = [0.0; 2];
        if let Some(half) = half.filter(|_| s.fit) {
            let (at, seen) = self.sky_seen(c, &turn).into();
            middle = at;
            k *= (half[0] / seen[0]).min(half[1] / seen[1]);
        }
        let fit = [
            [k, 0.0, -k * middle[0]],
            [0.0, k, -k * middle[1]],
            [0.0, 0.0, 1.0],
        ];
        let turn = math::mul(&fit, &turn);
        let [x, y] = [f64::from(s.pan) * w / h, f64::from(s.tilt)];
        let moved = [[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]];
        math::mul(&math::mul(&turn, &moved), &world)
    }

    /// The sky that takes the place of a node's picture, in the timeline's encoding.
    fn sky(&mut self, c: &Corrector, node: usize) -> Result<TexId, PlanError> {
        let (s, size, tl) = (&c.sky, self.size(), self.rq.timeline);
        let [w, h] = size.map(|n| n as f64);
        if s.kind == SkyKind::Picture {
            let (texture, info) = self.file_frame(s.file(), s.delay)?;
            let [iw, ih] = info.size.map(f64::from);
            // As large as it must be to cover the frame.
            let k = ih.min(iw * h / w);
            let on = [[k, 0.0, 0.5 * iw], [0.0, k, 0.5 * ih], [0.0, 0.0, 1.0]];
            let place = self.sky_place(c, Some([0.5 * iw / k, 0.5 * ih / k]));
            let m = math::mul(&on, &place);
            let at = self.block(sky::LEN);
            self.put_matrix(at + sky::PLACE, &m);
            let shrink = m[0][0].hypot(m[1][0]).max(1.0) as f32;
            let space = self.pack_space(s.color_space.unwrap_or(info.space));
            let u = [at as u32, space as u32];
            return Ok(self.pass(Op::SkyPicture, &[texture], size, &u, &[shrink]));
        }
        let place = self.sky_place(c, None);
        let to = math::to_f32(&Gamut::Rec709.convert_to(tl.gamut));
        let light = |c: [f32; 3]| math::apply(&to, c);
        let at = self.block(sky::LEN);
        self.put_matrix(at + sky::PLACE, &place);
        let wide = (w / h) as f32;
        let values: [(usize, &[f32]); 17] = [
            (sky::HORIZON, &[s.horizon - 0.5]),
            (sky::HAZE, &[s.haze]),
            (sky::ZENITH, &light(s.color)),
            (sky::NEAR_HORIZON, &light(s.horizon_color)),
            (sky::CLOUDS, &[s.clouds.clamp(0.0, 1.0)]),
            (sky::CLOUD_COLOR, &light(s.cloud_color)),
            (sky::COVER, &[s.cover.clamp(0.0, 1.0)]),
            (sky::SOFT, &[s.softness.clamp(0.0, 1.0)]),
            (sky::CLOUD_SIZE, &[s.cloud_size.max(0.01)]),
            (sky::STRETCH, &[s.stretch.max(0.05)]),
            (sky::DETAIL, &[0.3 + 0.45 * s.detail.clamp(0.0, 1.0)]),
            (sky::DRIFT, &[s.drift * self.frame as f32]),
            (sky::TIME, &[s.time + s.change * self.frame as f32]),
            (
                sky::SUN,
                &[
                    s.sun.max(0.0),
                    (s.sun_center[0] - 0.5) * wide,
                    s.sun_center[1] - 0.5,
                ],
            ),
            (sky::SUN_SIZE, &[s.sun_size.max(1e-3)]),
            (sky::SUN_COLOR, &light(s.sun_color)),
            (sky::GLARE, &[s.glare]),
        ];
        for (slot, v) in values {
            self.put(at + slot, v);
        }
        self.params[at + sky::PIXEL] = place[0][0].hypot(place[1][0]) as f32;
        let u = [at as u32, node as u32];
        let picture = self.base;
        Ok(self.pass(Op::SkyDraw, &[picture], size, &u, &[]))
    }

    /// Put a graded sky, with the key in alpha, behind what stands before it.
    fn join_sky(&mut self, s: &Sky, node: u32, picture: TexId, mut sky: TexId) -> TexId {
        let size = self.size();
        let clean = s.clean.clamp(0.0, 1.0);
        let adapts = s.match_color > 0.0 || s.match_light > 0.0;
        let (mut old, mut gain) = (picture, None);
        if clean > 0.0 || adapts || s.gaps > 0.0 {
            let light = self.pass(Op::SkyShare, &[picture, sky], size, &[node], &[]);
            if clean > 0.0 || s.gaps > 0.0 {
                // The sky close by, or what there is farther away.
                let (small, sigma) = self.reduced(light, self.pixels(0.02).max(1.0));
                let near = self.mean_of(small, sigma, 0);
                let (small, sigma) = self.reduced(small, 5.0 * sigma);
                let far = self.mean_of(small, sigma, 0);
                let size = self.textures[near];
                old = self.pass(Op::Lerp, &[near, far], size, &[], &[0.02]);
            }
            if s.gaps > 0.0 {
                let (small, sigma) = self.reduced(sky, self.pixels(0.5 * s.gaps).max(1.0));
                let around = self.mean_of(small, sigma, 0);
                let inputs = [picture, sky, old, around];
                sky = self.pass(Op::SkyGaps, &inputs, self.size(), &[node], &[]);
            }
            if adapts {
                let new = self.pass(Op::SkyShare, &[sky, sky], size, &[node], &[]);
                let [old, new_mean] = [self.mean(light), self.mean(new)];
                let f = [s.match_color, s.match_light, s.match_near].map(|v| v.clamp(0.0, 1.0));
                let near = if f[2] > 0.0 {
                    [light, new].map(|t| {
                        let (small, sigma) = self.reduced(t, self.pixels(0.25).max(1.0));
                        self.mean_of(small, sigma, 0)
                    })
                } else {
                    [old, new_mean]
                };
                let size = self.textures[near[0]];
                let inputs = [old, new_mean, near[0], near[1]];
                gain = Some(self.pass(Op::SkyGain, &inputs, size, &[], &f));
            }
        }
        let ids = [picture, sky, old, gain.unwrap_or(picture)];
        let u = [node, gain.is_some() as u32];
        self.pass(Op::SkyJoin, &ids, size, &u, &[clean])
    }

    fn original_detail(&mut self, t: &OriginalDetail, original: TexId, picture: TexId) -> TexId {
        let size = self.size();
        let sigma = self.pixels(t.size).max(0.5);
        let sharp = [picture, original];
        let soft = sharp.map(|i| {
            let (i, sigma) = self.reduced(i, sigma);
            self.mean_of(i, sigma, 0)
        });
        // Contrast is that of things larger than the detail.
        let wide = 3.0 * sigma.max(1.0);
        let near = self.contrast_means(soft, wide);
        // Where everything nearby is even, a wide area tells.
        let scale = self.textures[near[0]][1] as f32;
        let far = near.map(|i| {
            let (i, sigma) = self.reduced(i, 0.15 * scale);
            self.mean_of(i, sigma, 0)
        });
        let full = self.contrast_means(sharp, wide);
        let fits =
            [near, far, full].map(|m| self.pass(Op::DetailFit, &m, self.textures[m[0]], &[], &[]));
        let best = self.pass(Op::DetailBest, &fits, self.textures[fits[0]], &[], &[]);
        let from = self.pass(Op::DetailFrom, &[original, soft[1], best], size, &[], &[]);
        let lack = self.pass(
            Op::DetailLack,
            &[picture, soft[0], from],
            size,
            &[],
            &[t.keep],
        );
        // Without a limit it does not matter how strong the detail is.
        let near = if t.over > 0.0 {
            let (near, s) = self.reduced(lack, 2.0 * sigma);
            self.mean_of(near, s, 0)
        } else {
            lack
        };
        let f = [t.amount, t.color, t.over];
        self.pass(Op::DetailAdd, &[picture, lack, near], size, &[], &f)
    }

    /// Averages of two pictures of the same size and of their products. Sigma is in pixels
    /// of this picture.
    fn contrast_means(&mut self, of: [TexId; 2], sigma: f32) -> [TexId; 4] {
        let size = self.textures[of[0]];
        let sigma = sigma * size[1] as f32 / self.size()[1] as f32;
        let factor = (sigma / 2.0).floor().clamp(1.0, 16.0) as u32;
        // Every other pixel tells as much about so many.
        let step = if factor > 3 { 2 } else { 1 };
        let small = size.map(|n| n.div_ceil(factor));
        [0, 1, 2, 3].map(|what| {
            let u = [what, factor, step];
            let i = self.pass(Op::DetailStat, &of, small, &u, &[]);
            self.mean_of(i, sigma / factor as f32, 0)
        })
    }

    fn without_halos(&mut self, picture: TexId, t: &Halos) -> TexId {
        let size = self.size();
        let sigma = self.pixels(t.size).max(0.5);
        let counts = [t.purple, t.green].map(|v| (v > 0.0) as u32 as f32);
        let pack = self.pass(Op::HaloPack, &[picture], size, &[], &counts);
        let (small, s) = self.reduced(pack, sigma);
        let near = self.mean_of(small, s, 0);
        let edge = self.pass(Op::HaloEdge, &[picture, near], size, &[], &[]);
        let (small, s) = self.reduced(edge, sigma);
        let edge = self.mean_of(small, s, 0);
        let f = [t.purple, t.green, t.step, t.keep];
        self.pass(Op::HaloMend, &[picture, near, edge], size, &[], &f)
    }

    /// A picture so small that a blur with this sigma, in pixels, takes few samples, and
    /// sigma at that size.
    fn reduced(&mut self, tex: TexId, sigma: f32) -> (TexId, f32) {
        let factor = (sigma / 2.0).floor().clamp(1.0, 16.0) as u32;
        if factor == 1 {
            return (tex, sigma);
        }
        let size = self.textures[tex].map(|n| n.div_ceil(factor));
        let small = self.pass(Op::Down, &[tex], size, &[factor], &[]);
        (small, sigma / factor as f32)
    }

    /// The mean of a picture as a single pixel.
    fn mean(&mut self, mut tex: TexId) -> TexId {
        const FACTOR: u32 = 8;
        while self.textures[tex] != [1, 1] {
            let size = self.textures[tex].map(|n| n.div_ceil(FACTOR));
            tex = self.pass(Op::Down, &[tex], size, &[FACTOR], &[]);
        }
        tex
    }

    /// The key read from a matte file, times a linked key if there is one.
    fn matte_key(&mut self, m: &ExternalMatte, linked: Option<TexId>) -> Result<TexId, PlanError> {
        let (texture, info) = self.file_frame(m.file(), m.delay)?;
        let texture = self.straighten(texture, false);
        // Stretched over the source, so a matte of another size still fits.
        let k: [f32; 2] =
            std::array::from_fn(|i| info.size[i] as f32 / self.rq.source_size[i] as f32);
        let [a, b, x, c, d, y, reach] = self.framing().placement(self.rq.source_size, self.size());
        let f = [
            a * k[0],
            b * k[0],
            x * k[0],
            c * k[1],
            d * k[1],
            y * k[1],
            (reach * k[0].max(k[1])).max(1.0),
        ];
        let size = self.size();
        let framed = self.pass(Op::Resample, &[texture], size, &[], &f);
        let u = [m.channel as u32, m.invert as u32, linked.is_some() as u32];
        Ok(self.pass(
            Op::MatteKey,
            &[linked.unwrap_or(framed), framed],
            size,
            &u,
            &[],
        ))
    }

    /// Grow and soften a matte.
    fn refine_matte(&mut self, k: TexId, shrink_grow: f32, blur: f32) -> TexId {
        let k = self.grow(k, shrink_grow);
        self.soften(k, blur)
    }

    /// Even out a matte where the picture is even, and keep the edges that both
    /// have: a guided filter (He et al., 2010) with the brightness as the guide.
    /// Against noise, more counts as an edge the less even the whole picture is
    /// (after Li et al., 2014). Radii, thresholds and the sizes it is worked out at
    /// are those of DaVinci Resolve.
    fn clean_matte(
        &mut self,
        block: u32,
        k: TexId,
        picture: TexId,
        strength: f32,
        what: MatteCleaning,
    ) -> TexId {
        let strength = strength.clamp(0.0, 1.0);
        if strength == 0.0 {
            return k;
        }
        let size = self.size();
        let longer = size[0].max(size[1]) as f32;
        // How far it reaches at full strength, and how much smaller the picture may
        // get for that.
        let (most, factor) = match what {
            MatteCleaning::Noise => (0.02 * longer, 2),
            _ => (0.01 * longer, 4),
        };
        let reach = (strength * most - 1e-3).ceil().max(1.0) as u32;
        let factor = (size[0] / 320).clamp(1, factor);
        let factor = if reach < factor { 1 } else { factor };
        let reach = reach / factor;
        let small = size.map(|s| (s / factor).max(1));

        let packed = self.pass(Op::MattePack, &[k, picture], small, &[block], &[]);
        let mean = self.box_average(packed, reach);
        let root = strength.sqrt();
        let fit = if what == MatteCleaning::Noise {
            let spread = self.pass(Op::MatteSpread, &[mean], small, &[], &[]);
            let shrink = small[0].max(small[1]).div_ceil(48).clamp(1, 256);
            let tiny = small.map(|s| s.div_ceil(shrink));
            let tiny = self.pass(Op::Down, &[spread], tiny, &[shrink], &[]);
            let all = self.pass(Op::Average, &[tiny], [1, 1], &[], &[]);
            let f = [0.1 * root, 0.01 * root];
            self.pass(Op::MatteFit, &[mean, all], small, &[1], &f)
        } else {
            self.pass(Op::MatteFit, &[mean], small, &[0], &[0.005 * strength])
        };
        let fit = self.box_average(fit, reach);
        let u = [block, what as u32];
        self.pass(Op::MatteApply, &[k, fit, picture], size, &u, &[0.6 * root])
    }

    /// The plain average of the pixels within reach along both axes.
    fn box_average(&mut self, tex: TexId, reach: u32) -> TexId {
        let size = self.textures[tex];
        // Next to this sigma, all of them count the same.
        let row = self.pass(Op::GuideMean, &[tex], size, &[0, reach, 0], &[1e6]);
        self.pass(Op::GuideMean, &[row], size, &[1, reach, 0], &[1e6])
    }

    /// Grow a matte by a radius, or shrink it by a negative one.
    fn grow(&mut self, mut k: TexId, radius: f32) -> TexId {
        let size = self.size();
        // Without the rounding error of the fraction.
        let reach = (self.pixels(radius.abs()) + 1e-3).floor() as u32;
        // An 8K picture with the margin still fits into a texture.
        let reach = reach.min(255);
        let steps = super::shape::steps(reach);
        let sign = [radius.signum()];
        for step in &steps.round {
            let [list, count] = self.places(step);
            k = self.pass(Op::Grow, &[k], size, &[list, count], &sign);
        }
        let last = steps.lines.len().saturating_sub(1);
        for (i, step) in steps.lines.iter().enumerate() {
            let [list, count] = self.places(step);
            let (size, out, back) = match i {
                _ if i == last => (size, 0, steps.margin),
                0 => (size.map(|s| s + 2 * steps.margin), steps.margin, 0),
                _ => (size.map(|s| s + 2 * steps.margin), 0, 0),
            };
            k = self.pass(Op::Grow, &[k], size, &[list, count, out, back], &sign);
        }
        k
    }

    /// A list for [`Op::Grow`] and how long it is.
    fn places(&mut self, places: &[[i32; 2]]) -> [u32; 2] {
        let at = self.block(places.len() * 2);
        for (i, p) in places.iter().enumerate() {
            self.put(at + i * 2, &p.map(|v| v as f32));
        }
        [at as u32, places.len() as u32]
    }

    fn fit_to_source(&mut self, k: TexId, strength: f32) -> TexId {
        if strength <= 0.0 {
            return k;
        }
        let picture = self.framed();
        self.fit_to(picture, k, strength)
    }

    /// The brightness of areas for shadows, highlights and detail: the fast guided
    /// filter (He and Sun, 2015) of the picture by itself, in the sizes that DaVinci
    /// Resolve uses.
    fn tone(&mut self, c: &Corrector, block: usize, picture: TexId) -> Option<TexId> {
        looks_around(c).then(|| {
            let u = [block as u32, 0];
            let reach = c.primaries.tone_reach;
            let (mean, reach) = self.area_levels(picture, reach, 32, u);
            let fit = self.pass(
                Op::ToneSolve,
                &[mean],
                self.textures[mean],
                &[],
                &[TONE_EDGE],
            );
            self.box_average(fit, reach)
        })
    }

    /// Averages of [`Op::ToneLevel`], with its parameters, in a smaller picture, and how
    /// many pixels of that they reach. It is made smaller still if they would reach
    /// farther than `most`.
    fn area_levels(&mut self, picture: TexId, reach: f32, most: u32, u: [u32; 2]) -> (TexId, u32) {
        let size = self.size();
        let longer = size[0].max(size[1]) as f32;
        let reach = (reach.min(MAX_RADIUS) * longer).ceil() as u32;
        let factor = (size[0] / 320).clamp(1, 4).max(reach / most);
        let small = size.map(|s| (s / factor).max(1));
        let reach = (reach / factor).max(1);
        let level = self.pass(Op::ToneLevel, &[picture], small, &u, &[]);
        (self.box_average(level, reach), reach)
    }

    /// Bring out the structure of areas in a range of brightness, or take it away, as
    /// DaVinci Resolve does. Its filter weighs edges by the whole picture, like the
    /// gradient domain guided filter (Kou, Chen, Wen and Li, 2015).
    fn contrast_pop(&mut self, p: &ContrastPop, picture: TexId) -> TexId {
        let (mean, reach) = self.area_levels(picture, p.size, 128, [0, 1]);
        let small = self.textures[mean];
        let spread = self.pass(Op::MatteSpread, &[mean], small, &[], &[]);
        let all = self.mean(spread);
        let fit = self.pass(Op::PopSolve, &[mean, all], small, &[], &POP_EDGE);
        let areas = self.box_average(fit, reach);
        let f = [p.gain(), p.low, p.high, p.softness.clamp(0.0, 1.0)];
        self.pass(Op::ContrastPop, &[picture, areas], self.size(), &[], &f)
    }

    /// Turn bands back into gradients. The true value of a pixel is at most half a
    /// step from the one it was rounded to, so smoothing may not go further. Where
    /// grain or texture is, few neighbours are equal, and there are no bands either.
    fn remove_bands(&mut self, picture: TexId, step: f32) -> TexId {
        let size = self.size();
        let share = self.pass(Op::BandShare, &[picture], size, &[], &[step]);
        let share = self.box_average(share, 4);
        // Bands are as wide in every size of a picture. Going from far to near leaves
        // no pattern. A small picture is enough for the far part, as the limit holds
        // for what comes of it.
        let halvings = (size[1] as f32 / 270.0).log2().round().clamp(0.0, 4.0) as u32;
        let small = match 1 << halvings {
            1 => picture,
            n => self.pass(Op::Down, &[picture], size.map(|s| s.div_ceil(n)), &[n], &[]),
        };
        let mut smooth = small;
        for (first, steps) in [(small, 4), (picture, halvings)] {
            smooth = match self.textures[first] == self.textures[smooth] {
                true => smooth,
                false => self.upsample(smooth),
            };
            for i in (0..steps).rev() {
                let size = self.textures[first];
                smooth = self.pass(Op::BandSmooth, &[smooth, first], size, &[1 << i], &[step]);
            }
        }
        self.pass(Op::BandMix, &[picture, smooth, share], size, &[], &[])
    }

    /// Make sizes of texture stronger or weaker.
    fn texture_sizes(&mut self, t: &Texture, picture: TexId) -> TexId {
        // The smallest size is one pixel in HD. In a larger picture it covers what is
        // finer still, and a smaller one does not have it.
        let octave = (self.size()[1] as f32 / 1080.0).log2().round() as i32;
        let (light, color) = (t.sizes(), if t.apart { t.color } else { [0.0; 6] });
        let amount = |level: usize| match level as i32 - octave {
            ..0 => [light[0], color[0]],
            i => [light, color].map(|s| s.get(i as usize).copied().unwrap_or(0.0)),
        };
        let most = (6 + octave).max(0) as usize;
        let Some(top) = (0..most).rev().find(|&l| amount(l) != [0.0; 2]) else {
            return picture;
        };
        let mut levels = vec![picture];
        if t.apart {
            levels[0] = self.pass(Op::Opponent, &[picture], self.size(), &[], &[]);
        }
        while levels.len() <= top {
            let last = levels[levels.len() - 1];
            let size = self.textures[last];
            if size[0].min(size[1]) < 8 {
                break;
            }
            levels.push(self.pass(Op::Halve, &[last], size.map(|s| s.div_ceil(2)), &[], &[]));
        }
        let tone = [t.shadows, t.midtones, t.highlights, t.low, t.high];
        let mut above = None;
        for (level, &own) in levels.iter().enumerate().rev() {
            // From a finer level the edges are still sharp. The step from the finest one
            // to the next changes nothing that shows.
            let steps = level.saturating_sub(1).min(texture::STEPS);
            let weights = self.block(texture::WEIGHTS + 2);
            self.put(weights, &texture::weights(steps));
            let [light, color] = amount(level);
            self.put(
                weights + texture::WEIGHTS,
                &[color, 0.42 * t.color_strength],
            );
            let u = [
                steps,
                weights,
                above.is_some() as usize,
                (level == 0) as usize,
                t.apart as usize,
            ];
            let f = [[light, 0.5 * t.strength].as_slice(), &tone].concat();
            let inputs = [own, levels[level - steps], above.unwrap_or(own)];
            let size = self.textures[own];
            above = Some(self.pass(Op::TextureBand, &inputs, size, &u.map(|v| v as u32), &f));
        }
        above.unwrap_or(picture)
    }

    /// Gaussian average of all four channels.
    fn average(&mut self, t: TexId, sigma: f32) -> TexId {
        self.mean_of(t, sigma, 0)
    }

    /// Fit a matte to the edges of a picture, after the guided filter of He, Sun
    /// and Tang (2010): around each pixel, find how colors inside and outside
    /// differ, and take the matte from the picture that way.
    fn fit_to(&mut self, picture: TexId, k: TexId, strength: f32) -> TexId {
        let strength = strength.clamp(0.0, 1.0);
        if strength == 0.0 {
            return k;
        }
        let sigma = self.pixels(GUIDE_REACH * strength).max(1.0);
        let (small, sigma, means) = self.guide_means(picture, k, sigma);
        let fit = self.pass(Op::GuideSolve, &means, small, &[], &[GUIDE_NOISE]);
        let fit = self.average(fit, sigma);
        let amount = [(strength * 10.0).min(1.0)];
        self.pass(
            Op::GuideApply,
            &[picture, fit, k],
            self.size(),
            &[],
            &amount,
        )
    }

    /// The averages that show how a matte follows from the picture around each pixel,
    /// their size, and `sigma` at that size.
    fn guide_means(&mut self, picture: TexId, k: TexId, sigma: f32) -> ([u32; 2], f32, [TexId; 4]) {
        let factor = (sigma / 2.0).floor().clamp(1.0, 16.0) as u32;
        let size = self.size();
        let small = size.map(|s| s.div_ceil(factor));
        let mut both = self.pass(Op::ObjectKey, &[picture, k], size, &[], &[]);
        if factor > 1 {
            both = self.pass(Op::Down, &[both], small, &[factor], &[]);
        }
        let sigma = sigma / factor as f32;
        let means = [0, 1, 2, 3].map(|what| self.mean_of(both, sigma, what));
        (small, sigma, means)
    }

    /// Gaussian average of what [`Op::GuideMean`] makes of a picture.
    fn mean_of(&mut self, t: TexId, sigma: f32, what: u32) -> TexId {
        let size = self.textures[t];
        let reach = (sigma * 2.5).ceil() as u32;
        let row = self.pass(Op::GuideMean, &[t], size, &[0, reach, what], &[sigma]);
        self.pass(Op::GuideMean, &[row], size, &[1, reach, 0], &[sigma])
    }

    /// Even out noise in all channels, and keep the edges that any of them has.
    fn pre_filter(&mut self, picture: TexId, strength: f32) -> TexId {
        if strength <= 0.0 {
            return picture;
        }
        let fit = self.color_filter(picture, picture, 15.0 * strength, &[0, 1, 2], 0.002);
        let inputs = [picture, fit[0], fit[1], fit[2]];
        self.pass(Op::FilterApply, &inputs, self.size(), &[0], &[])
    }

    /// Even out a matte and take over the edges of the picture.
    fn post_filter(&mut self, picture: TexId, k: TexId, strength: f32) -> TexId {
        if strength <= 0.0 {
            return k;
        }
        let fit = self.color_filter(picture, k, 10.0 * strength, &[3], 0.001);
        self.pass(Op::FilterApply, &[picture, fit[0]], self.size(), &[1], &[])
    }

    /// The fast guided filter (He and Sun, 2015) with the colors of the picture as
    /// the guide, on a picture 640 pixels wide, as DaVinci Resolve does it.
    fn color_filter(
        &mut self,
        picture: TexId,
        k: TexId,
        reach: f32,
        what: &[u32],
        noise: f32,
    ) -> Vec<TexId> {
        let [w, h] = self.size();
        let small = if w > 640 {
            [640, (h * 640 / w).max(1)]
        } else {
            [w, h]
        };
        // Whole pixels; 0.3 times 10 is a bit less than 3 in floating point.
        let reach = (reach + 1e-4).clamp(1.0, 15.0) as u32;
        let packed = self.pass(Op::FilterPack, &[picture, k], small, &[], &[]);
        let means = [0, 1, 2, 3].map(|part| {
            let row = [0, reach, part];
            let row = self.pass(Op::GuideMean, &[packed], small, &row, &[1e6]);
            self.pass(Op::GuideMean, &[row], small, &[1, reach, 0], &[1e6])
        });
        what.iter()
            .map(|&channel| {
                let fit = self.pass(Op::FilterSolve, &means, small, &[channel], &[noise]);
                self.box_average(fit, reach)
            })
            .collect()
    }

    fn soften(&mut self, k: TexId, blur: f32) -> TexId {
        let small = self.blur(k, [self.pixels(blur); 3]);
        // Bring a reduced matte back to full size.
        self.upsample(small)
    }

    fn size(&self) -> [u32; 2] {
        self.rq.output_size
    }

    /// A length given as a fraction of image height, in pixels. Bounded so the
    /// cost of a blur stays bounded too.
    fn pixels(&self, fraction: f32) -> f32 {
        fraction.clamp(-MAX_RADIUS, MAX_RADIUS) * self.size()[1] as f32
    }

    // ── Graph traversal ─────────────────────────────────────────────────────

    /// The picture of `target`, and the rendered `alpha` node if one is asked for.
    fn graph(
        &mut self,
        g: &'a NodeGraph,
        target: NodeId,
        alpha: Option<NodeId>,
        source: Lazy,
    ) -> Result<(Lazy, Option<TexId>), PlanError> {
        let mut order = g.order_to(target)?;
        if let Some(a) = alpha {
            for n in g.order_to(a)? {
                if !order.iter().any(|o| o.id == n.id) {
                    order.push(n);
                }
            }
        }
        let mut uses: HashMap<NodeId, usize> = HashMap::new();
        for n in &order {
            for i in n.inputs.iter().copied().chain(n.key_input) {
                *uses.entry(i).or_default() += 1;
            }
        }
        if let Some(a) = alpha {
            *uses.entry(a).or_default() += 1;
        }
        let needed = |n: &&Node| match &n.kind {
            NodeKind::Corrector { corrector } => corrector.original_detail.is_active(),
            _ => false,
        };
        let original = order.iter().any(needed).then(|| self.realize(&source));
        let source = original.map_or(source, Lazy::texture);
        let before = std::mem::replace(&mut self.original, original);
        let mut values: HashMap<NodeId, Lazy> = HashMap::from([(INPUT, source)]);
        for n in order {
            // Anything read more than once is rendered once and shared.
            for i in n.inputs.iter().copied().chain(n.key_input) {
                if uses[&i] > 1 || n.key_input == Some(i) {
                    let id = self.realize(&values[&i]);
                    values.insert(i, Lazy::texture(id));
                }
            }
            let value = self.node(g, n, &values)?;
            values.insert(n.id, value);
        }
        self.original = before;
        let key = alpha.map(|a| {
            let id = self.realize(&values[&a]);
            values.insert(a, Lazy::texture(id));
            id
        });
        let picture = values.remove(&target);
        Ok((picture.expect("the target was just rendered"), key))
    }

    fn realize(&mut self, v: &Lazy) -> TexId {
        if v.nodes.is_empty() && !v.raw {
            return v.source;
        }
        self.emit_chain(v.clone(), None, 0)
    }

    fn emit_chain(&mut self, v: Lazy, out_block: Option<usize>, mode: u32) -> TexId {
        let list = self.params.len() as u32;
        self.params.extend(v.nodes.iter().map(|&n| n as f32));
        let u = [
            if v.raw {
                self.input_block as u32 + 1
            } else {
                0
            },
            out_block.map_or(0, |b| b as u32 + 1),
            list,
            v.nodes.len() as u32,
            mode,
            v.key_from.is_some() as u32,
        ];
        let inputs = [v.source, v.key_from.unwrap_or(v.source), self.base];
        self.pass(Op::Chain, &inputs, self.size(), &u, &[])
    }

    /// Correct the lens. A matte has no brightness to correct.
    fn straighten(&mut self, tex: TexId, picture: bool) -> TexId {
        let l = self.rq.lens;
        if l == Lens::default() {
            return tex;
        }
        if let Some(done) = self.straight.get(&tex) {
            return *done;
        }
        let [bend, zoom] = l.bend();
        let by = |v: f32| v.clamp(-1.0, 1.0) * crate::fringes::REACH;
        let f = [
            bend,
            zoom,
            by(l.red_fringe),
            by(l.blue_fringe),
            l.vignette.clamp(0.0, 1.0) * 3.0,
            by(l.red_edge),
            by(l.blue_edge),
        ];
        let u = [if picture {
            self.input_block as u32 + 1
        } else {
            0
        }];
        let done = self.pass(Op::Lens, &[tex], self.textures[tex], &u, &f);
        self.straight.insert(tex, done);
        done
    }

    /// The clip's picture at a frame, with only dead pixels and the lens corrected.
    fn source(&mut self, frame: u32) -> TexId {
        let raw = self.frame_texture(frame);
        let whole = self.repair(raw);
        self.straighten(whole, true)
    }

    /// Cover the dead pixels in a frame of the clip.
    fn repair(&mut self, frame: TexId) -> TexId {
        const CELL: u32 = 64;
        let size = self.textures[frame];
        let cells = size.map(|s| s.div_ceil(CELL));
        let inside = |p: &&DeadPixel| p.at[0] < size[0] && p.at[1] < size[1];
        let dead = self.rq.dead.iter().take(DeadPixel::COUNT).filter(inside);
        let dead: Vec<_> = dead.collect();
        if dead.is_empty() {
            return frame;
        }
        if let Some(done) = self.whole.get(&frame) {
            return *done;
        }
        let at = match self.dead {
            Some(at) => at,
            None => {
                let mut lists = vec![Vec::new(); (cells[0] * cells[1]) as usize];
                for p in dead {
                    let reach = p.reach.min(DeadPixel::MOST);
                    let from = p.at.map(|v| v.saturating_sub(reach) / CELL);
                    let to = [0, 1].map(|k| ((p.at[k] + reach) / CELL).min(cells[k] - 1));
                    for (y, x) in
                        (from[1]..=to[1]).flat_map(|y| (from[0]..=to[0]).map(move |x| (y, x)))
                    {
                        lists[(y * cells[0] + x) as usize].push([p.at[0], p.at[1], reach]);
                    }
                }
                let at = self.params.len();
                let mut next = at + lists.len() + 1;
                for l in &lists {
                    self.params.push(next as f32);
                    next += 3 * l.len();
                }
                self.params.push(next as f32);
                let entries = lists.iter().flatten().flatten().map(|v| *v as f32);
                self.params.extend(entries);
                self.dead = Some(at);
                at
            }
        };
        let u = [at as u32, cells[0]];
        let done = self.pass(Op::Repair, &[frame], size, &u, &[]);
        self.whole.insert(frame, done);
        done
    }

    /// The clip's unprocessed picture at a frame.
    fn frame_texture(&mut self, frame: u32) -> TexId {
        let same = |s: &&SourceFrame| s.frame == frame && s.matte.is_none();
        if let Some(s) = self.sources.iter().find(same) {
            return s.texture;
        }
        let texture = self.texture(self.rq.source_size);
        self.sources.push(SourceFrame {
            matte: None,
            frame,
            texture,
        });
        texture
    }

    /// What `node` receives when the clip is at another frame. The grade keeps
    /// its present settings, so that only the picture differs.
    fn neighbour(&mut self, g: &'a NodeGraph, node: &Node, frame: u32) -> Result<TexId, PlanError> {
        let source = self.source(frame);
        let here = std::mem::replace(&mut self.frame, frame);
        let mut v = Lazy::raw(self.resample(source));
        for (g, target) in self.done.clone() {
            v = self.graph(g, target, None, v)?.0;
        }
        v = self
            .graph(g, *node.inputs.first().unwrap_or(&INPUT), None, v)?
            .0;
        let id = self.realize(&v);
        self.frame = here;
        Ok(id)
    }

    /// Smaller copies of a picture, down to a size where a few pixels span any
    /// likely movement.
    fn pyramid(&mut self, picture: TexId) -> Vec<(TexId, [u32; 2])> {
        let mut levels = Vec::new();
        let (mut tex, mut size) = (picture, self.size());
        while levels.is_empty() || (size[1] > 90 && levels.len() < 6) {
            size = size.map(|s| s.div_ceil(2));
            tex = self.pass(Op::Down, &[tex], size, &[2], &[]);
            levels.push((tex, size));
        }
        levels
    }

    /// Where the content of a picture, given as its pyramid, is in another one.
    /// The vectors count pixels at [`motion_scale`]. A `far` search finds faster
    /// movement, but may take one part of a repeating pattern for another.
    fn motion(&mut self, own: &[(TexId, [u32; 2])], other: TexId, far: bool) -> TexId {
        let theirs = self.pyramid(other);
        let mut motion = None;
        for (&(a, size), &(b, _)) in own.iter().zip(&theirs).skip(finest(own)).rev() {
            let inputs = [a, b, motion.unwrap_or(a)];
            let u = [motion.is_some() as u32, far as u32];
            motion = Some(self.pass(Op::Motion, &inputs, size, &u, &[]));
        }
        motion.expect("a pyramid has levels")
    }

    /// Replace what is in this frame but in neither of its neighbours.
    fn remove_dirt(
        &mut self,
        g: &'a NodeGraph,
        node: &Node,
        dirt: f32,
        source: TexId,
    ) -> Result<TexId, PlanError> {
        let at = self.frame;
        if at == 0 || at + 1 >= self.rq.frames {
            return Ok(source);
        }
        let size = self.size();
        let own = self.pyramid(source);
        let mut beside = [source; 2];
        for (slot, frame) in beside.iter_mut().zip([at - 1, at + 1]) {
            let other = self.neighbour(g, node, frame)?;
            let motion = self.motion(&own, other, false);
            *slot = self.pass(Op::Warp, &[other, motion], size, &[motion_scale(&own)], &[]);
        }
        let [a, b] = beside;
        let threshold = 0.2 * 0.1f32.powf(dirt.clamp(0.0, 1.0));
        let found = self.pass(Op::FindDirt, &[source, a, b], size, &[], &[threshold]);
        Ok(self.pass(Op::FixDirt, &[source, a, b, found], size, &[], &[]))
    }

    /// Bring the light of every area to its average over some frames. As many are
    /// taken before as after, so that what changes steadily stays as it is.
    fn even_out(
        &mut self,
        g: &'a NodeGraph,
        node: &Node,
        amount: f32,
        block: usize,
        source: TexId,
    ) -> Result<TexId, PlanError> {
        let at = self.frame;
        let last = self.rq.frames.max(at + 1) - 1;
        let reach = match at.min(last - at) {
            // Close to the ends there is more to gain from other frames.
            0 | 1 => MAX_TEMPORAL,
            n => n.min(MAX_TEMPORAL),
        };
        let frames = at.saturating_sub(reach)..=(at + reach).min(last);
        let factor = self.size()[1].div_ceil(90);
        let small = self.size().map(|s| s.div_ceil(factor));
        // Fine enough for light that flickers in a part of the picture, and coarse
        // enough to leave out what moves there.
        let sigma = small[1] as f32 * 0.06;
        let u = [block as u32, factor];
        let own = self.pass(Op::FlickerLevel, &[source], small, &u, &[]);
        let levels = self.pyramid(source);
        let mut sum = None;
        for frame in frames.filter(|f| *f != at) {
            let other = self.neighbour(g, node, frame)?;
            // Motion is looked for in a frame of about the same light. Otherwise
            // the search would find places as bright as here, and no flicker.
            let level = self.pass(Op::FlickerLevel, &[other], small, &u, &[]);
            let rough = self.pass(Op::FlickerShift, &[own, level, own], small, &[0], &[]);
            let rough = self.average(rough, sigma);
            let rough = self.pass(Op::FlickerSum, &[own, rough, rough], small, &[1], &[]);
            let block = [block as u32];
            // The sum of one frame counts half.
            let alike = self.pass(
                Op::FlickerFix,
                &[other, rough],
                self.size(),
                &block,
                &[-2.0],
            );
            let motion = self.motion(&levels, alike, false);
            let scale = [motion_scale(&levels)];
            let other = self.pass(Op::Warp, &[other, motion], self.size(), &scale, &[]);
            let other = self.pass(Op::FlickerLevel, &[other], small, &u, &[]);
            let guess = self.pass(Op::FlickerShift, &[own, other, own], small, &[0], &[]);
            let guess = self.average(guess, sigma);
            let shift = self.pass(Op::FlickerShift, &[own, other, guess], small, &[1], &[]);
            let shift = self.average(shift, sigma);
            let inputs = [sum.unwrap_or(own), guess, shift];
            let first = [sum.is_none() as u32];
            sum = Some(self.pass(Op::FlickerSum, &inputs, small, &first, &[]));
        }
        let Some(sum) = sum else { return Ok(source) };
        let u = [block as u32];
        Ok(self.pass(Op::FlickerFix, &[source, sum], self.size(), &u, &[amount]))
    }

    /// Average a node's input with neighbouring frames along the motion.
    fn temporal(
        &mut self,
        g: &'a NodeGraph,
        node: &Node,
        nr: &NoiseReduction,
        source: TexId,
    ) -> Result<TexId, PlanError> {
        let (size, at) = (self.size(), self.frame);
        let reach = nr.temporal_frames.min(MAX_TEMPORAL);
        let last = self.rq.frames.max(at + 1) - 1;
        let frames: Vec<u32> = (at.saturating_sub(reach)..=(at + reach).min(last))
            .filter(|f| *f != at)
            .collect();
        let own = if nr.temporal_motion && !frames.is_empty() {
            self.pyramid(source)
        } else {
            Vec::new()
        };
        let mut sum = source;
        for (i, &frame) in frames.iter().enumerate() {
            let other = self.neighbour(g, node, frame)?;
            let motion = nr.temporal_motion.then(|| self.motion(&own, other, false));
            let gain = if i + 1 == frames.len() {
                1.0 / (frames.len() + 1) as f32
            } else {
                1.0
            };
            sum = self.pass(
                Op::Temporal,
                &[sum, source, other, motion.unwrap_or(source)],
                size,
                &[motion.is_some() as u32, motion_scale(&own)],
                &[nr.temporal_luma * 0.12, nr.temporal_chroma * 0.24, gain],
            );
        }
        Ok(sum)
    }

    /// Neural noise reduction that looks at neighbouring frames as well. Before the
    /// first and after the last frame, time runs backwards.
    fn fast_denoise(
        &mut self,
        g: &'a NodeGraph,
        node: &Node,
        nr: &NoiseReduction,
        source: TexId,
    ) -> Result<TexId, PlanError> {
        let (at, last) = (self.frame as i64, self.rq.frames as i64 - 1);
        let reach = DENOISE_REACH as i64;
        let mut others: Vec<(u32, TexId)> = Vec::new();
        for i in (-reach..=reach).filter(|i| *i != 0) {
            let near = (at + i).abs();
            let frame = if near > last { 2 * last - near } else { near }.max(0) as u32;
            let known = others.iter().find(|o| o.0 == frame).map(|o| o.1);
            let picture = match known {
                Some(p) => p,
                None if frame == self.frame => source,
                None => self.neighbour(g, node, frame)?,
            };
            others.push((frame, picture));
        }
        let kind = EffectKind::Denoise(self.noise_level(nr));
        Ok(self.effect(kind, source, None, others))
    }

    /// A smaller picture averages some noise away.
    fn noise_level(&self, nr: &NoiseReduction) -> f32 {
        nr.ai * AI_NOISE * self.scale().min(1.0) as f32
    }

    /// Blur what moves between this frame and the next, or the one before at the
    /// end. The blur is the same to both sides, so either will do.
    fn motion_blur(
        &mut self,
        g: &'a NodeGraph,
        node: &Node,
        shutter: f32,
        block: usize,
        source: TexId,
    ) -> Result<TexId, PlanError> {
        let at = self.frame;
        let beside = match at {
            _ if at + 1 < self.rq.frames => at + 1,
            0 => return Ok(source),
            _ => at - 1,
        };
        let own = self.pyramid(source);
        let other = self.neighbour(g, node, beside)?;
        let motion = self.motion(&own, other, true);
        let (scale, longest) = (motion_scale(&own), self.pixels(MAX_STREAK));
        let reach = (longest / scale as f32).ceil() as u32;
        let mut fastest = motion;
        for axis in 0..2 {
            let size = self.textures[motion];
            fastest = self.pass(Op::Fastest, &[fastest], size, &[axis, reach], &[]);
        }
        Ok(self.pass(
            Op::MotionBlur,
            &[source, motion, fastest],
            self.size(),
            &[block as u32, scale],
            &[shutter * 0.5, longest],
        ))
    }

    /// What a node gets on another frame, as if the clip stood there.
    fn as_at(&mut self, g: &'a NodeGraph, node: &Node, frame: u32) -> Result<TexId, PlanError> {
        let now = std::mem::replace(&mut self.now, frame);
        let picture = self.neighbour(g, node, frame);
        self.now = now;
        picture
    }

    /// Other frames over this one, or the same again and again.
    fn trails(
        &mut self,
        g: &'a NodeGraph,
        node: &Node,
        t: &Trails,
        block: usize,
        source: TexId,
    ) -> Result<TexId, PlanError> {
        let (at, last) = (self.frame, self.rq.frames.max(self.frame + 1) - 1);
        let most = t.frames.clamp(1, super::trails::MOST);
        // How many copies lie between each one and this frame, and the frame it is from.
        let copies: Vec<(u32, u32)> = match t.kind {
            TrailKind::Smear => (at.saturating_sub(most)..=(at + most).min(last))
                .filter(|f| *f != at)
                .map(|f| (0, f))
                .collect(),
            _ if t.same_frame => (1..=most).map(|n| (n, at)).collect(),
            _ => (1..=most.min(at)).map(|n| (n, at - n)).collect(),
        };
        let size = self.size();
        let [w, h] = size.map(|n| n as f32);
        let blend = TrailBlend::ALL.iter().position(|b| *b == t.blend);
        let mut sum = source;
        for (i, &(n, frame)) in copies.iter().enumerate() {
            let other = match frame == at {
                true => source,
                false => self.neighbour(g, node, frame)?,
            };
            let n = n as f32;
            let (sin, cos) = (t.turn * n).to_radians().sin_cos();
            let zoom = t.zoom.max(0.1).powf(n);
            let [a, b] = [cos / zoom, sin / zoom];
            let (up, right) = t.pan_angle.to_radians().sin_cos();
            let far = t.pan * n * h;
            let [x, y] = [w * 0.5 + right * far, h * 0.5 - up * far];
            let from = [w * 0.5 - a * x - b * y, h * 0.5 - a * y + b * x];
            let ends = (i == 0) as u32 | ((i + 1 == copies.len()) as u32) << 1;
            let u = [block as u32, blend.unwrap_or(0) as u32, ends];
            let weight = t.fade.clamp(0.0, 1.0).powf(n);
            let f = [weight, t.brighter, t.colorful, a, b, from[0], from[1]];
            sum = self.pass(Op::Trail, &[sum, source, other], size, &u, &f);
        }
        Ok(sum)
    }

    fn node(
        &mut self,
        g: &'a NodeGraph,
        n: &Node,
        values: &HashMap<NodeId, Lazy>,
    ) -> Result<Lazy, PlanError> {
        let first = &values[n.inputs.first().ok_or(GraphError::NoInput(n.id))?];
        let size = self.size();
        match &n.kind {
            NodeKind::Corrector { corrector } => {
                let linked = n.key_input.map(|k| values[&k].source);
                if !g.is_on(n) {
                    let block = self.pack_node(&Corrector::default(), 0)?;
                    return Ok(first.clone().then(block));
                }
                // Masks of the node itself keep their exact edges.
                let own = corrector
                    .object
                    .is_active()
                    .then(|| self.object_key(&corrector.object, None));
                let own = if corrector.matte.is_active() {
                    Some(self.matte_key(&corrector.matte, own)?)
                } else {
                    own
                };
                let own = if corrector.depth.enabled {
                    Some(self.depth_key(&corrector.depth, own))
                } else {
                    own
                };
                let screened;
                let (own, first) = if corrector.screen.enabled {
                    let source = self.realize(first);
                    let (key, clean) = self.screen_key(corrector, source, own)?;
                    screened = Lazy::texture(clean);
                    (Some(key), &screened)
                } else {
                    (own, first)
                };
                let key = match (own, linked) {
                    (Some(own), Some(linked)) => {
                        let k = &corrector.key;
                        let f = [k.input_gain, k.input_offset, k.input_invert as u32 as f32];
                        let mode = if k.input_adds { 4 } else { 3 };
                        Some(self.pass(Op::KeyMix, &[own, linked], size, &[mode], &f))
                    }
                    _ => own.or(linked),
                };
                let keyed = match (own, linked) {
                    (Some(_), _) => flag::KEYED | flag::MASKED,
                    (None, Some(_)) => flag::KEYED | flag::LINKED,
                    _ => 0,
                };
                let block = self.pack_node(corrector, keyed)?;
                if is_spatial(corrector) {
                    let mut source = self.realize(first);
                    let nr = &corrector.noise_reduction;
                    // Neighbours are used as they are, or each would need
                    // neighbours of its own.
                    let mut here = self.frame == self.now;
                    let dirt = corrector.repair.dirt;
                    let mut clean = source;
                    let trails = &corrector.trails;
                    if trails.kind == TrailKind::Steps && here {
                        let held = super::trails::held(trails, self.frame);
                        if held != self.frame {
                            clean = self.as_at(g, n, held)?;
                            // Its neighbours are not those of this frame.
                            here = false;
                            let limited = key.is_some() || selects(corrector);
                            if !limited && corrector.channels == [true; 3] {
                                source = clean;
                            }
                        }
                    }
                    let flicker = corrector.repair.flicker;
                    if flicker > 0.0 && here {
                        clean = self.even_out(g, n, flicker.min(1.0), block, clean)?;
                    }
                    if dirt > 0.0 && here {
                        clean = self.remove_dirt(g, n, dirt, clean)?;
                    }
                    if ai_uses_time(nr, self.rq.frames) {
                        if here {
                            clean = self.fast_denoise(g, n, nr, clean)?;
                        }
                    } else if uses_time(nr) && here {
                        clean = self.temporal(g, n, nr, clean)?;
                    }
                    let shutter = corrector.motion_blur.shutter;
                    if shutter > 0.0 && here {
                        clean = self.motion_blur(g, n, shutter, block, clean)?;
                    }
                    if matches!(trails.kind, TrailKind::Trails | TrailKind::Smear) && here {
                        clean = self.trails(g, n, trails, block, clean)?;
                    }
                    let sizing = woven(&corrector.sizing, corrector.film.weave, self.frame);
                    let shake = &corrector.camera_shake;
                    let sizing = shaken(&sizing, shake, self.frame as f32, self.size());
                    let mut clean = self.moved(&sizing, clean);
                    if shake.is_active() && shake.shutter > 0.0 {
                        let way = way_of_shake(shake, self.frame as f32);
                        let at = [0.5 + sizing.pan, 0.5 + sizing.tilt];
                        // Before the grade, a picture is not in the node's space yet.
                        let here = self.block(node::LEN);
                        self.put_transfer(here + node::TF, self.rq.timeline);
                        clean = self.sweep(&way, at, here as u32, clean);
                    }
                    return self.spatial_node(corrector, block, source, clean, key);
                }
                if key.is_some() {
                    let source = self.realize(first);
                    let base = Lazy {
                        key_from: key,
                        ..Lazy::texture(source)
                    };
                    return Ok(base.then(block));
                }
                Ok(first.clone().then(block))
            }
            _ if !g.is_on(n)
                || (n.kind.is_mixer() && n.inputs.len() < 2 && n.kind != NodeKind::Combiner) =>
            {
                Ok(first.clone())
            }
            NodeKind::Effect { effect } if effect.script().is_some() => {
                let script = self.script(effect)?.expect("just checked");
                let source = self.realize(first);
                let key = n.key_input.filter(|_| script.uses_key);
                let key = key.map(|k| values[&k].source);
                let kind = EffectKind::Script(script, effect.params.clone());
                Ok(Lazy::texture(self.effect(kind, source, key, Vec::new())))
            }
            NodeKind::Effect { effect } => {
                let source = self.realize(first);
                let reach = self.rq.reach.iter().find(|r| r.effect == *effect);
                let mut others = Vec::new();
                if let Some(r) = reach.filter(|r| !r.frames.is_empty()) {
                    // Like other tools that look at neighbours.
                    if self.frame != self.now {
                        return Ok(Lazy::texture(source));
                    }
                    for &frame in &r.frames {
                        others.push((frame, self.neighbour(g, n, frame)?));
                    }
                }
                let key = n.key_input.map(|k| values[&k].source);
                let kind = EffectKind::Plugin(effect.clone());
                Ok(Lazy::texture(self.effect(kind, source, key, others)))
            }
            NodeKind::Parallel => {
                let ids: Vec<TexId> = n.inputs.iter().map(|i| self.realize(&values[i])).collect();
                let before = self.realize(&values[&g.parting(n)?]);
                let mut acc = ids[0];
                for &id in &ids[1..] {
                    acc = self.pass(Op::Parallel, &[acc, id, before], size, &[], &[]);
                }
                Ok(Lazy::texture(acc))
            }
            NodeKind::Layer { modes } => {
                let ids: Vec<TexId> = n.inputs.iter().map(|i| self.realize(&values[i])).collect();
                let mut acc = ids[0];
                for (i, &id) in ids.iter().enumerate().skip(1) {
                    let mode = modes.get(i).copied().unwrap_or_default();
                    acc = self.pass(Op::Layer, &[acc, id], size, &[mode.index()], &[]);
                }
                Ok(Lazy::texture(acc))
            }
            NodeKind::Combiner => {
                let ids: Vec<TexId> = (0..3)
                    .map(|i| n.inputs.get(i).unwrap_or(&n.inputs[0]))
                    .map(|i| self.realize(&values[i]))
                    .collect();
                Ok(Lazy::texture(self.pass(Op::Combine, &ids, size, &[], &[])))
            }
            NodeKind::KeyMixer => {
                let ids: Vec<TexId> = n.inputs.iter().map(|i| self.realize(&values[i])).collect();
                let mut acc = ids[0];
                for &id in &ids[1..] {
                    let mode = if acc == ids[0] { 2 } else { 1 };
                    acc = self.pass(Op::KeyMix, &[acc, id], size, &[mode], &AS_IT_IS);
                }
                Ok(Lazy::texture(acc))
            }
        }
    }

    fn moved(&mut self, sizing: &NodeSizing, picture: TexId) -> TexId {
        if sizing.is_neutral() {
            return picture;
        }
        let size = self.size();
        let f = Sizing {
            pan: sizing.pan,
            tilt: sizing.tilt,
            zoom: sizing.zoom,
            rotation: sizing.rotation,
            flip_x: sizing.flip_x,
            flip_y: sizing.flip_y,
        }
        .placement(size, size);
        self.pass(Op::Resample, &[picture], size, &[], &f)
    }

    /// Size of the picture relative to its source.
    fn scale(&self) -> f64 {
        self.size()[1] as f64 / self.rq.source_size[1] as f64
    }

    fn effect(
        &mut self,
        kind: EffectKind,
        input: TexId,
        key: Option<TexId>,
        others: Vec<(u32, TexId)>,
    ) -> TexId {
        self.effects.push(EffectCall {
            kind,
            frame: self.frame,
            scale: self.scale(),
            key,
            others,
        });
        let u = [self.effects.len() as u32 - 1];
        self.pass(Op::Effect, &[input], self.size(), &u, &[])
    }

    fn spatial_node(
        &mut self,
        c: &Corrector,
        block: usize,
        source: TexId,
        mut clean: TexId,
        key: Option<TexId>,
    ) -> Result<Lazy, PlanError> {
        let size = self.size();
        let b = block as u32;
        let nr = &c.noise_reduction;
        let mut noisy = source;
        if c.repair.bands > 0.0 {
            clean = self.remove_bands(clean, c.repair.bands);
            noisy = clean;
        }
        if nr.ai > 0.0 && nr.blend > 0.0 && !ai_uses_time(nr, self.rq.frames) {
            let level = self.noise_level(nr);
            clean = self.effect(EffectKind::Denoise(level), clean, None, Vec::new());
        }
        if nr.luma > 0.0 || nr.chroma > 0.0 {
            for i in 0..nr.radius.clamp(1, 5) {
                // Later, coarser scales see less noise, so the threshold drops.
                let k = 0.5f32.powi(i as i32);
                let f = [nr.luma * 0.12 * k, nr.chroma * 0.24 * k];
                if let Some(spacing) = self.spacing(i) {
                    clean = self.pass(Op::Atrous, &[clean], size, &[spacing], &f);
                }
            }
        }
        if nr.blend < 1.0 && clean != noisy {
            clean = self.pass(Op::Lerp, &[noisy, clean], size, &[], &[nr.blend]);
        }

        if c.halos.is_active() {
            clean = self.without_halos(clean, &c.halos);
        }
        if c.dehaze.amount != 0.0 {
            clean = self.dehaze(b as usize, clean, &c.dehaze);
        }
        if c.relight.enabled {
            clean = self.relight(c, clean);
        }

        // Like Resolve, a node selects in the picture that enters it, not in what its own
        // noise reduction makes of that.
        let finesse = &c.qualifier.finesse;
        let matte = (c.qualifier.enabled && finesse.is_spatial()).then(|| {
            let even = self.pre_filter(source, finesse.pre_filter);
            let mut k = self.pass(Op::Qualify, &[even], size, &[b], &[]);
            k = self.clean_matte(b, k, source, finesse.denoise, MatteCleaning::Noise);
            if finesse.black_clip != 0.0 || finesse.white_clip != 1.0 {
                k = self.pass(Op::MatteClip, &[k], size, &[b], &[]);
            }
            k = self.clean_matte(b, k, source, finesse.clean_black, MatteCleaning::Black);
            k = self.clean_matte(b, k, source, finesse.clean_white, MatteCleaning::White);
            if [finesse.shadow, finesse.midtone, finesse.highlight] != [1.0; 3] {
                k = self.pass(Op::MatteTone, &[k, source], size, &[b], &[]);
            }
            k = self.post_filter(source, k, finesse.post_filter);
            k = self.grow(k, finesse.shrink_grow);
            k = self.grow(k, finesse.open_close);
            k = self.grow(k, -finesse.open_close);
            k = self.soften(k, finesse.blur);
            self.fit_to(source, k, finesse.edge_fit)
        });

        let selects = key.is_some() || selects(c);
        let rays_from_key = c.rays.amount > 0.0 && c.rays.from_key && selects;
        let stars_from_key = c.starburst.amount > 0.0 && c.starburst.from_key && selects;
        let reflections_from_key = c.reflections.amount > 0.0 && c.reflections.from_key && selects;
        let lights_from_key = rays_from_key || stars_from_key || reflections_from_key;
        let covered = (selects && (c.patch.enabled || lights_from_key)).then(|| {
            let ids = [
                source,
                source,
                matte.unwrap_or(source),
                key.unwrap_or(source),
            ];
            let u = [b, matte.is_some() as u32, key.is_some() as u32];
            self.pass(Op::Finish, &ids, size, &u, &[])
        });
        if let (true, Some(covered)) = (c.patch.enabled, covered) {
            clean = self.patch(&c.patch, clean, covered);
        }

        if c.sky.is_active() {
            clean = self.sky(c, block)?;
        }

        let mut g = match self.tone(c, block, clean) {
            Some(areas) => self.pass(Op::Grade, &[clean, areas], size, &[b, 1], &[]),
            None => self.pass(Op::Grade, &[clean], size, &[b], &[]),
        };
        if c.skin.amount > 0.0 {
            g = self.smooth_skin(&c.skin, g);
        }
        if pops(c) {
            g = self.contrast_pop(&c.contrast_pop, g);
        }
        if c.texture.is_active() {
            g = self.texture_sizes(&c.texture, g);
        }
        if let Some(amount) = c.blur.detail() {
            let soft = self.blur(g, [self.pixels(c.blur.sharpen_radius).max(0.4); 3]);
            let mut inputs = vec![g, soft];
            if c.blur.sharpen_edges > 0.0 {
                inputs.push(self.find_edges(
                    g,
                    self.pixels(c.blur.sharpen_radius),
                    c.blur.sharpen_edges,
                ));
            }
            let limited = inputs.len() as u32 - 2;
            let f = [amount, c.blur.coring];
            g = self.pass(Op::Sharpen, &inputs, size, &[limited], &f);
        }
        if let Some(original) = self.original.filter(|_| c.original_detail.is_active()) {
            g = self.original_detail(&c.original_detail, original, g);
        }
        if c.blur.blur.iter().any(|&r| r > 0.0) {
            let soft = self.blur(g, c.blur.blur.map(|r| self.pixels(r.max(0.0))));
            g = self.upsample(soft);
        }
        if c.lens_blur.radius > 0.0 {
            g = self.lens_blur(c, b as usize, g);
        }
        if c.distort.is_active() {
            g = self.distort(c, g);
        }
        if c.stylize.is_active() {
            let space = c.color_space.unwrap_or(self.rq.timeline);
            g = self.stylize(&c.stylize, space, g);
        }
        if c.prism.is_active() {
            g = self.prism(&c.prism, b, g);
        }
        if c.camera_blur.is_active() {
            let m = &c.camera_blur;
            let center = self.light_place(c, m.follow_window, m.center);
            g = self.sweep(m, center, b, g);
        }
        if c.mosaic.size > 0.0 {
            g = self.mosaic(&c.mosaic, b, g);
        }
        if c.glow.amount > 0.0 {
            let threshold = 0.18 * c.glow.threshold.exp2();
            let hot = self.pass(Op::GlowExtract, &[g], size, &[b], &[threshold]);
            let soft = self.blur(hot, [self.pixels(c.glow.radius).max(0.5); 3]);
            let [red, green, blue] = c.glow.tint.map(|t| t.max(0.0) * c.glow.amount);
            let f = [red, green, blue, 0.0];
            g = self.pass(Op::GlowAdd, &[g, soft], size, &[b], &f);
        }
        let mut rays = None;
        if c.rays.amount > 0.0 {
            let key = covered.filter(|_| rays_from_key);
            let light = self.rays(c, b, g, key);
            if rays_from_key {
                rays = Some(light);
            } else {
                g = self.add_rays(&c.rays, b, g, light, false);
            }
        }
        let mut stars = None;
        if c.starburst.amount > 0.0 {
            let key = covered.filter(|_| stars_from_key);
            let light = self.stars(&c.starburst, b, g, key);
            if stars_from_key {
                stars = Some(light);
            } else {
                let s = &c.starburst;
                g = self.add_light(s.tint, s.amount, b, g, light, false);
            }
        }
        let mut reflected = None;
        if c.reflections.amount > 0.0 {
            let l = &c.reflections;
            let key = covered.filter(|_| reflections_from_key);
            let light = self.reflections(l, b, g, key);
            if reflections_from_key {
                reflected = light;
            } else if let Some(light) = light {
                g = self.add_light(l.tint, l.amount, b, g, light, false);
            }
        }
        if c.mist.amount > 0.0 {
            let light = self.pass(Op::GlowExtract, &[g], size, &[b], &[0.0]);
            let soft = self.blur(light, [self.pixels(c.mist.radius).max(0.5); 3]);
            let f = [c.mist.amount.min(1.0); 4];
            g = self.pass(Op::GlowAdd, &[g, soft], size, &[b], &f);
        }

        let d = &c.damage;
        if d.is_active() {
            let size = d.size.clamp(0.0, 0.02);
            let f = [d.dirt, size, d.scratches, d.bright];
            g = self.pass(Op::Damage, &[g], self.size(), &[b, self.frame, d.seed], &f);
        }

        if c.tv.enabled {
            let space = c.color_space.unwrap_or(self.rq.timeline);
            g = self.television(&c.tv, space, g);
        }
        if c.compression.enabled {
            let space = c.color_space.unwrap_or(self.rq.timeline);
            g = self.compress(&c.compression, space, g);
        }

        let whole = c.flare.follow_window && selects;
        if c.flare.amount > 0.0 && !whole {
            g = self.flare(c, b, g, g, false);
        }
        if c.gate.enabled {
            g = self.gate(&c.gate, b, g);
        }
        let mut inputs = [Some(source), Some(g), matte, key];
        for i in &mut inputs {
            i.get_or_insert(source);
        }
        let ids = inputs.map(|i| i.expect("filled above"));
        let apart = c.sky.is_active();
        let u = [
            b,
            matte.is_some() as u32,
            key.is_some() as u32,
            apart as u32,
        ];
        let mut done = self.pass(Op::Finish, &ids, size, &u, &[]);
        if apart {
            done = self.join_sky(&c.sky, b, source, done);
        }
        if let Some(light) = rays {
            done = self.add_rays(&c.rays, b, done, light, true);
        }
        if let Some(light) = stars {
            let s = &c.starburst;
            done = self.add_light(s.tint, s.amount, b, done, light, true);
        }
        if let Some(light) = reflected {
            let l = &c.reflections;
            done = self.add_light(l.tint, l.amount, b, done, light, true);
        }
        if c.flare.amount > 0.0 && whole {
            done = self.flare(c, b, done, g, true);
        }
        Ok(Lazy::texture(done))
    }

    /// Gaussian blur; the result may be smaller than the input for wide radii.
    fn blur(&mut self, src: TexId, sigma: [f32; 3]) -> TexId {
        let widest = sigma.iter().copied().fold(0.0, f32::max);
        if widest < 0.05 {
            return src;
        }
        let mut factor = 1u32;
        while widest / factor as f32 > MAX_SIGMA && factor < 32 {
            factor *= 2;
        }
        let (mut tex, mut size) = (src, self.textures[src]);
        if factor > 1 {
            size = size.map(|s| s.div_ceil(factor));
            tex = self.pass(Op::Down, &[tex], size, &[factor], &[]);
        }
        // The block average already contributed some blur; remove its variance.
        let k = factor as f32;
        let box_variance = (k * k - 1.0) / 12.0;
        let s = sigma.map(|s| ((s * s - box_variance).max(0.0)).sqrt() / k);
        let reach = (s.iter().copied().fold(0.0, f32::max) * 3.0).ceil() as u32;
        for axis in 0..2 {
            tex = self.pass(Op::Blur, &[tex], size, &[axis, reach], &s);
        }
        tex
    }

    /// Where edges are, and as far around them as sharpening with this radius, in
    /// pixels, changes the picture.
    fn find_edges(&mut self, picture: TexId, radius: f32, least: f32) -> TexId {
        // Wide enough that single grains do not count.
        let wide = radius.max(1.2);
        let soft = self.blur(picture, [wide; 3]);
        let found = self.pass(Op::Steps, &[soft], self.size(), &[], &[wide, least]);
        self.blur(found, [wide * 1.5; 3])
    }

    fn upsample(&mut self, tex: TexId) -> TexId {
        if self.textures[tex] == self.size() {
            return tex;
        }
        self.pass(Op::Lerp, &[tex, tex], self.size(), &[], &[1.0])
    }

    // ── Packing ─────────────────────────────────────────────────────────────

    fn pack_input(&mut self) -> usize {
        self.pack_space(self.rq.source_space)
    }

    /// From another color space to the timeline's.
    fn pack_space(&mut self, src: ColorSpace) -> usize {
        let at = self.block(input::LEN);
        let tl = self.rq.timeline;
        self.put_transfer(at + input::TF, src);
        self.put_matrix(at + input::MATRIX, &src.gamut.convert_to(tl.gamut));
        self.put_transfer(at + input::TL_TF, tl);
        self.params[at + input::BYPASS] = (src == tl) as u32 as f32;
        at
    }

    fn pack_output(&mut self) -> Result<usize, PlanError> {
        let at = self.block(output::LEN);
        let (tl, out) = (self.rq.timeline, self.rq.output);
        self.put(at + output::LUT, &[-1.0]);
        if let Some(ratio) = self.rq.blanking.filter(|r| *r > 0.0 && r.is_finite()) {
            let [w, h] = self.size().map(|s| s as f32);
            let bars = [(w - h * ratio) * 0.5, (h - w / ratio) * 0.5];
            self.put(at + output::BARS, &bars.map(|b| b.max(0.0).round()));
        }
        let framing = self.framing();
        if self.rq.source_size != self.size() || framing != Sizing::default().into() {
            // Grades must not lift the black around the picture.
            let [a, b, x, c, d, y, _] = framing.placement(self.rq.source_size, self.size());
            let [w, h] = self.rq.source_size.map(|s| s as f32);
            self.put(at + output::EDGE, &[a, b, x, c, d, y, w, h]);
        }
        if self.rq.keep_timeline {
            self.params[at + output::BYPASS] = 1.0;
            return Ok(at);
        }
        if let Some(name) = self.rq.output_lut {
            let (lut, offset) = self.table(name)?;
            if lut.kind != LutKind::ThreeD {
                return Err(PlanError::MissingLut(name.to_owned()));
            }
            self.put(at + output::LUT, &[offset as f32, lut.size as f32]);
            return Ok(at);
        }
        // Media that is not being rendered may legitimately sit on the gamut
        // boundary, so only colors that arrive from a larger gamut are eased in.
        let tone = out.resolve_tone_map(self.rq.source_space);
        let wider = tone != ToneMap::None || self.rq.source_space.gamut != out.used_gamut();
        let clamp = !out.space.transfer.is_scene_referred();
        self.pack_display(at, tl, tone, out, wider, clamp);
        Ok(at)
    }

    /// Fill an output block at `at` with a conversion. `wider`: colors may lie outside
    /// of the new gamut.
    fn pack_display(
        &mut self,
        at: usize,
        from: ColorSpace,
        tone: ToneMap,
        out: &OutputTransform,
        wider: bool,
        clamp: bool,
    ) {
        // What is allowed, which another matrix then brings into the display's space.
        let used = out.used_gamut();
        if used != out.space.gamut {
            self.params[at + output::LIMIT] = 1.0;
            self.put_matrix(at + output::FROM_LIMIT, &used.convert_to(out.space.gamut));
        }
        let gamut = render::rendering_gamut(tone, out.space.gamut);
        let peak = out.effective_peak();
        self.put_transfer(at + output::TL_TF, from);
        self.put_transfer(at + output::TF, out.space);
        self.put_matrix(at + output::TO_RENDER, &from.gamut.convert_to(gamut));
        self.params[at + output::PEAK] = peak / 100.0;
        self.params[at + output::CLAMP] = clamp as u32 as f32;
        if out.gamut_compress && wider && !out.space.transfer.is_scene_referred() {
            self.params[at + output::COMPRESS] = render::compress_scale();
        }
        let mut to_display = gamut.convert_to(used);
        match tone {
            ToneMap::Neutral => {
                let ts = ToneScale::new(peak as f64);
                self.params[at + output::TONE] = 1.0;
                self.put(at + output::SCALE, &[ts.m2, ts.s2, ts.g, ts.toe]);
            }
            ToneMap::Aces1 { peak } => {
                self.params[at + output::TONE] = 2.0;
                self.put_matrix(
                    at + output::AP0_TO_AP1,
                    &Gamut::AcesAp0.convert_to(Gamut::AcesAp1),
                );
                to_display = Gamut::AcesAp1.convert_to(used);
                if peak == render::Aces1Peak::SdrVideo {
                    self.params[at + output::SURROUND] = render::ACES_DIM_SURROUND;
                    self.params[at + output::ODT_SAT] = render::ACES_ODT_SATURATION;
                }
                self.params[at + output::NITS] = render::aces_peak_nits(peak) / 100.0;
                self.params[at + output::PEAK] = render::aces_peak_nits(peak) / 100.0;
                // The ACES transforms define their own clipping.
                self.params[at + output::COMPRESS] = 0.0;
                self.params[at + output::TABLE] = self.params.len() as f32;
                self.params.extend(render::aces_tone_table(peak));
            }
            ToneMap::Aces2 { limit } => {
                let limit = limit.gamut(used);
                to_display = limit.convert_to(used);
                self.params[at + output::TONE] = 3.0;
                self.params[at + output::COMPRESS] = 0.0;
                self.params[at + output::TABLE] = self.params.len() as f32;
                self.params.extend(aces2::display_block(peak, limit).iter());
            }
            ToneMap::Auto | ToneMap::None => {}
        }
        self.put_matrix(at + output::TO_DISPLAY, &to_display);
    }

    /// The block of a node's color space transform, or 0 if it changes nothing.
    fn pack_transform(&mut self, t: &SpaceTransform, node: ColorSpace) -> usize {
        let from = t.from.unwrap_or(node);
        let out = OutputTransform {
            space: t.to.unwrap_or(self.rq.timeline),
            tone_map: t.tone_map,
            peak_nits: t.peak_nits,
            gamut_compress: t.gamut_compress,
            gamut_limit: t.gamut_limit,
        };
        let tone = out.resolve_tone_map(from);
        let limited = out.used_gamut() != out.space.gamut;
        if from == out.space && tone == ToneMap::None && !limited {
            return 0;
        }
        let at = self.block(output::LEN);
        self.put(at + output::LUT, &[-1.0]);
        let wider = tone != ToneMap::None || from.gamut != out.used_gamut();
        // Without tone mapping, what is brighter than white stays for later nodes.
        self.pack_display(at, from, tone, &out, wider, tone != ToneMap::None);
        at
    }

    fn pack_film(&mut self, f: &FilmLook, space: ColorSpace) -> usize {
        let at = self.block(film::LEN);
        let [w, h] = self.size().map(|s| s as f32);
        let light = f.flicker * 0.25 * 2.0 * super::point::hash3(self.frame as i32, 0, 0xF11C)[0];
        // Tints that leave the brightness as it is.
        let tint = |hue: f32| {
            let c: [f32; 3] =
                std::array::from_fn(|i| ((hue - i as f32 / 3.0) * std::f32::consts::TAU).cos());
            let y = math::dot(super::point::LUMA, c);
            c.map(|v| (v - y) * f.split_tone * 0.05)
        };
        let signal = |v| space.transfer.encode(v);
        self.put(
            at,
            &[
                light.exp2(),
                f.vignette,
                f.vignette_size.clamp(0.0, 0.95),
                w / h,
                f.richness,
                f.skin,
                f.bleach_bypass,
                f.fade,
                signal(0.0),
                signal(0.18),
            ],
        );
        self.put(at + film::SHADOWS, &tint(f.shadow_hue));
        self.put(at + film::HIGHLIGHTS, &tint(f.highlight_hue));
        at
    }

    /// `keyed`: flags for a key that comes from outside the block.
    fn pack_node(&mut self, c: &Corrector, keyed: u32) -> Result<usize, PlanError> {
        let at = self.block(node::LEN);
        let tl = self.rq.timeline;
        let space = c.color_space.unwrap_or(tl);
        let mut flags = 0;
        self.put_transfer(at + node::TF, space);
        self.put_transfer(at + node::TL_TF, tl);
        if space != tl {
            flags |= flag::CONVERT;
            self.put_matrix(at + node::TO_NODE, &tl.gamut.convert_to(space.gamut));
            self.put_matrix(at + node::FROM_NODE, &space.gamut.convert_to(tl.gamut));
        }

        flags |= self.pack_primaries(at, &c.primaries);
        let p = &c.primaries;
        let light = c.light(space.gamut, self.frame);
        if p.temperature != 0.0 || p.tint != 0.0 || light.is_some() {
            flags |= flag::WHITE;
            let white = white::balance_matrix(space.gamut, p.temperature as f64, p.tint as f64);
            let m = light.map_or(white, |l| math::mul(&white, &l));
            self.put_matrix(at + node::WHITE, &m);
        }
        flags |= self.pack_log_wheels(at, &c.log_wheels);
        flags |= self.pack_hdr(at, &c.hdr, space.gamut);
        flags |= self.pack_mixer(at, &c.mixer);
        flags |= self.pack_curves(at, &c.curves);
        flags |= self.pack_perceptual(at, c, space.gamut);
        flags |= self.pack_slice(at, &c.slice);
        flags |= keyed | self.pack_key(at, c);
        if c.despill.amount > 0.0 {
            flags |= flag::DESPILL;
            let (sin, cos) = (c.despill.hue * std::f32::consts::TAU).sin_cos();
            self.put(at + node::DESPILL, &[cos, sin, c.despill.amount.min(1.0)]);
        }
        if c.even_out.is_active() {
            let e = &c.even_out;
            let [l, a, b] =
                perceptual::oklab(space.gamut, e.color.map(f64::from)).map(|v| v as f32);
            let chroma = a.hypot(b).max(1e-6);
            let l = l.max(super::point::EVEN_DARK);
            let share = [e.hue, e.saturation, e.luminance].map(|v| v.min(1.0));
            self.put(at + node::EVEN, &[a / chroma, b / chroma, l, chroma / l]);
            self.put(at + node::EVEN_SHARE, &share);
        }

        if c.blend != BlendMode::Normal || c.channels != [true; 3] {
            flags |= flag::JOIN;
            self.params[at + node::BLEND] = c.blend.index() as f32;
            let kept = c.channels.map(|on| on as u32 as f32);
            self.put(at + node::CHANNELS, &kept);
        }
        if c.film.changes_color() {
            self.params[at + node::FILM] = self.pack_film(&c.film, space) as f32;
        }
        if c.grain.amount > 0.0 {
            flags |= flag::GRAIN;
            let seed = c.grain.seed.wrapping_mul(7919).wrapping_add(self.frame) & 0xFF_FFFF;
            self.put(
                at + node::GRAIN,
                &[
                    c.grain.amount,
                    c.grain.size.max(0.0),
                    c.grain.saturation,
                    seed as f32,
                ],
            );
        }
        if let Some(r) = c
            .lut
            .as_ref()
            .filter(|r| r.intensity > 0.0 && !r.name.is_empty())
        {
            let (lut, offset) = self.table(&r.name)?;
            flags |= flag::LUT;
            let kind = if lut.kind == LutKind::OneD { 0.0 } else { 1.0 };
            self.put(
                at + node::LUT,
                &[offset as f32, kind, lut.size as f32, r.intensity],
            );
            self.put(at + node::LUT_MIN, &lut.domain_min);
            let scale: [f32; 3] =
                std::array::from_fn(|i| 1.0 / (lut.domain_max[i] - lut.domain_min[i]));
            self.put(at + node::LUT_SCALE, &scale);
        }
        if let Some(t) = &c.transform {
            self.params[at + node::TRANSFORM] = self.pack_transform(t, space) as f32;
        }
        self.params[at + node::FLAGS] = flags as f32;
        Ok(at)
    }

    fn pack_primaries(&mut self, at: usize, p: &Primaries) -> u32 {
        let mut flags = 0;
        let levels = p.levels();
        for (c, l) in levels[..3].iter().enumerate() {
            self.params[at + node::OFFSET + c] = l.offset;
            self.params[at + node::LIFT + c] = l.lift;
            self.params[at + node::GAIN + c] = l.gain;
            self.params[at + node::INV_GAMMA + c] = l.power;
        }
        let y = levels[3];
        self.put(
            at + node::Y_OFFSET,
            &[y.offset, y.lift, y.gain, y.power, p.lum_mix.max(0.0)],
        );
        if levels != Primaries::default().levels() {
            flags |= flag::PRIMARY;
        }
        if p.contrast != 1.0 {
            flags |= flag::CONTRAST;
            let k = p.contrast.clamp(0.0, 1.99);
            let slope = if k > 1.0 { 1.0 / (2.0 - k) } else { k };
            self.put(at + node::CONTRAST, &[slope, p.pivot.clamp(0.01, 0.99)]);
            if p.contrast_s_curve && k > 1.0 {
                flags |= flag::S_CURVE;
                self.put(at + node::S_CURVE, &contrast(k, p.pivot.clamp(0.01, 0.99)));
            }
        }
        if [p.shadows, p.highlights, p.midtone_detail] != [0.0; 3] {
            flags |= flag::TONE;
            let [s, h] = [p.shadows, p.highlights].map(|v| v.clamp(-1.0, 1.0));
            let tones = super::point::tone_params(s, h, p.midtone_detail);
            self.put(at + node::SHADOWS, &tones);
        }
        if p.color_boost != 0.0 {
            flags |= flag::BOOST;
            // Taking color away works faster than adding it.
            let v = p.color_boost;
            self.params[at + node::BOOST] = 0.402_044 * if v > 0.0 { v } else { v / 0.7 };
        }
        if p.hue != 0.0 || p.saturation != 1.0 {
            flags |= flag::SATURATION;
            let m = saturation_matrix(p.saturation.max(0.0), p.hue);
            self.put(at + node::SATURATION, m.as_flattened());
        }
        flags
    }

    fn pack_log_wheels(&mut self, at: usize, w: &LogWheels) -> u32 {
        let none = LogWheel::default();
        if (w.shadow, w.midtone, w.highlight) == (none, none, none) {
            return 0;
        }
        let low = w.low_range.clamp(0.01, 0.98);
        let limits = [low, w.high_range.clamp(low + 0.01, 0.99)];
        let of = |channel: fn(&LogWheel) -> f32| {
            [&w.shadow, &w.midtone, &w.highlight].map(|z| channel(z) + z.master)
        };
        let settings = [of(|z| z.r), of(|z| z.g), of(|z| z.b)];
        for (i, wheels) in settings.iter().enumerate() {
            // Channels that move alike share a table.
            let same = settings[..i].iter().position(|other| other == wheels);
            self.params[at + node::LOG + i] = match same {
                Some(k) => self.params[at + node::LOG + k],
                None => {
                    let start = self.params.len() as f32;
                    self.params.extend(log_wheels(*wheels, limits));
                    start
                }
            };
        }
        flag::LOG_WHEELS
    }

    fn pack_hdr(&mut self, at: usize, h: &HdrWheels, gamut: Gamut) -> u32 {
        let to_xyz = gamut.to_xyz_visible();
        self.put_matrix(at + node::HDR_TO_XYZ, &to_xyz);
        self.put_matrix(at + node::HDR_FROM_XYZ, &math::inverse(&to_xyz));
        let gains = |z: &HdrZone| -> [f32; 3] {
            let far = (z.x.hypot(z.y) / HdrZone::MOST_BALANCE).max(1.0);
            [z.exposure, z.x / far, z.y / far]
        };
        self.put(at + node::HDR_GLOBAL, &gains(&h.global));
        self.params[at + node::HDR_SAT] = h.global.saturation;
        let slope = if h.contrast > 1.0 {
            h.contrast.powi(4)
        } else {
            h.contrast.max(0.0)
        };
        self.put(at + node::HDR_CONTRAST, &[slope - 1.0, h.pivot]);
        self.params[at + node::HDR_BLACK] = h.black_offset * BLACK_OFFSET;
        let zones = h.zones();
        let mut ramps = [[0.0; 2]; 6];
        // From the middle outward, so that a steep zone can push the next one.
        for (order, above) in [([2, 1, 0], false), ([3, 4, 5], true)] {
            let mut end = None;
            for i in order {
                ramps[i] = ramp_of(zones[i], above, &mut end);
            }
        }
        for (i, (z, ramp)) in zones.into_iter().zip(ramps).enumerate() {
            let [e, x, y] = gains(z);
            let values = [e, x, y, z.saturation, ramp[0], ramp[1]];
            self.put(at + node::HDR_ZONES + i * 6, &values);
        }
        let more = self.params.len();
        for e in &h.extra {
            let ([stops, x, y], z) = (gains(&e.zone), &e.zone);
            let [start, width] = ramp_of(z, e.above, &mut None);
            let above = e.above as u32 as f32;
            self.params
                .extend([stops, x, y, z.saturation, start, width, above]);
        }
        self.put(at + node::HDR_MORE, &[more as f32, h.extra.len() as f32]);
        let idle = h.black_offset == 0.0
            && h.contrast == 1.0
            && h.extra.iter().all(|e| e.zone.is_neutral())
            && h.global.is_neutral()
            && h.zones().iter().all(|z| z.is_neutral());
        if idle { 0 } else { flag::HDR }
    }

    fn pack_mixer(&mut self, at: usize, m: &RgbMixer) -> u32 {
        let rows = if m.monochrome {
            [m.red; 3]
        } else {
            [m.red, m.green, m.blue]
        };
        self.put(at + node::MIXER, rows.as_flattened());
        if rows == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            0
        } else if m.preserve_luminance {
            flag::MIXER | flag::PRESERVE_LUM
        } else {
            flag::MIXER
        }
    }

    fn pack_curves(&mut self, at: usize, c: &Curves) -> u32 {
        let mut flags = 0;
        let last = (CURVE_SIZE - 1) as f32;
        for (i, (curve, mirror)) in [&c.r, &c.g, &c.b, &c.y]
            .into_iter()
            .zip([1, 2, 3, 0].map(|k| c.mirror[k]))
            .enumerate()
        {
            let strength = mirror * c.intensity;
            let neutral = |c: &Curve| c.is_neutral(|x| x);
            let mut slot = -1.0;
            if strength != 0.0 && !(neutral(&c.master) && neutral(curve)) {
                flags |= flag::CURVES;
                slot = self.params.len() as f32;
                let values = c.master.sample(CURVE_SIZE, Domain::Straight);
                let values = curve.eval_all(&values, Domain::Straight);
                let values = values.iter().enumerate().map(|(i, v)| {
                    let x = i as f32 / last;
                    x + (v - x) * strength
                });
                self.params.extend(values);
            }
            self.params[at + node::CURVES + i] = slot;
        }
        if let Some(s) = c.soft_clip {
            flags |= flag::SOFT_CLIP;
            let soft = |v: f32| v.clamp(1e-5, 1.0) * 0.25;
            self.put(
                at + node::CLIP,
                &[s.low, s.high, soft(s.low_soft), soft(s.high_soft)],
            );
        }
        flags
    }

    /// Bake every hue-, luminance- and saturation-keyed tool into tables.
    fn pack_perceptual(&mut self, at: usize, c: &Corrector, gamut: Gamut) -> u32 {
        self.put_matrix(at + node::TO_LMS, &perceptual::rgb_to_lms(gamut));
        self.put_matrix(at + node::FROM_LMS, &perceptual::lms_to_rgb(gamut));
        self.put(at + node::HUE_LUT, &[-1.0, -1.0, -1.0, -1.0]);
        let h = &c.hue_curves;
        let mut active = false;
        let or_one = |curve: &Curve, n: usize, d: Domain| {
            if curve.is_empty() {
                vec![1.0; n]
            } else {
                curve.sample(n, d)
            }
        };
        let stops = |gain: f32| gain.max(1e-3).log2();

        let hue_idle = h.hue_vs_hue.is_neutral(|_| 0.0)
            && h.hue_vs_sat.is_neutral(|_| 1.0)
            && h.hue_vs_lum.is_neutral(|_| 1.0);
        if !hue_idle {
            active = true;
            let shift = if h.hue_vs_hue.is_empty() {
                vec![0.0; HUE_TABLE]
            } else {
                h.hue_vs_hue.sample(HUE_TABLE, Domain::Periodic)
            };
            let sat = or_one(&h.hue_vs_sat, HUE_TABLE, Domain::Periodic);
            let lum = or_one(&h.hue_vs_lum, HUE_TABLE, Domain::Periodic);
            self.params[at + node::HUE_LUT] = self.params.len() as f32;
            for i in 0..HUE_TABLE {
                self.params
                    .extend([shift[i], sat[i].max(0.0), stops(lum[i])]);
            }
        }
        if !h.lum_vs_sat.is_neutral(|_| 1.0) {
            active = true;
            self.params[at + node::LUM_LUT] = self.params.len() as f32;
            self.params.extend(
                h.lum_vs_sat
                    .sample(AXIS_TABLE, Domain::Open)
                    .iter()
                    .map(|v| v.max(0.0)),
            );
        }
        if !(h.sat_vs_sat.is_neutral(|_| 1.0) && h.sat_vs_lum.is_neutral(|_| 1.0)) {
            active = true;
            let sat = or_one(&h.sat_vs_sat, AXIS_TABLE, Domain::Open);
            let lum = or_one(&h.sat_vs_lum, AXIS_TABLE, Domain::Open);
            self.params[at + node::SAT_LUT] = self.params.len() as f32;
            for i in 0..AXIS_TABLE {
                self.params.extend([sat[i].max(0.0), stops(lum[i])]);
            }
        }
        if c.warper
            .points
            .iter()
            .any(|p| p.dx != 0.0 || p.dy != 0.0 || p.lum != 0.0)
        {
            active = true;
            self.params[at + node::WARP] = self.params.len() as f32;
            let table = bake_warp(&c.warper);
            self.params.extend(table);
        }
        if !c.warper.pins.iter().all(WarpPin::is_neutral) {
            active = true;
            let list = self.params.len() as f32;
            let kept = c.warper.pins.len().min(MAX_PINS);
            self.put(at + node::PINS, &[list, kept as f32]);
            for p in &c.warper.pins[..kept] {
                self.params.extend([
                    p.x, p.y, p.dx, p.dy, p.exposure, p.range, p.low, p.high, p.pivot,
                ]);
            }
        }
        for (i, w) in c.warper.chroma_luma.iter().enumerate() {
            self.params[at + node::AXIS + i] = -1.0;
            if w.points.iter().any(|p| p.dx != 0.0 || p.dy != 0.0) {
                active = true;
                self.params[at + node::AXIS + i] = self.params.len() as f32;
                let (sn, cs) = w.axis.to_radians().sin_cos();
                self.put(at + node::AXIS_DIR + i * 2, &[cs, sn]);
                self.params.extend(bake_axis(w));
            }
        }
        if active { flag::PERCEPTUAL } else { 0 }
    }

    fn pack_slice(&mut self, at: usize, s: &ColorSlice) -> u32 {
        let vector = |v: &&SliceVector| v.hue == 0.0 && v.saturation == 1.0 && v.density == 0.0;
        if (s.saturation, s.density, s.hue) == (1.0, 0.0, 0.0) && s.vectors().iter().all(vector) {
            return 0;
        }
        self.params[at + node::SLICE] = self.params.len() as f32;
        for i in 0..SLICE_TABLE {
            let hue = i as f32 / (SLICE_TABLE - 1) as f32 * 360.0;
            self.params.extend(slice_at(s, hue));
        }
        let turned = 0.5 * (1.0 + s.saturation_balance.clamp(-1.0, 1.0));
        self.put(
            at + node::SLICE_MIX,
            &[s.density_depth, s.saturation_depth, turned],
        );
        flag::SLICE
    }

    fn pack_key(&mut self, at: usize, c: &Corrector) -> u32 {
        let mut flags = 0;
        let q = &c.qualifier;
        if q.enabled {
            flags |= flag::QUALIFIER | flag::KEYED;
            let mode = match q.mode {
                QualifierMode::Hsl => 0.0,
                QualifierMode::Rgb => 1.0,
                QualifierMode::Luma => 2.0,
                QualifierMode::ThreeD => 3.0,
            };
            self.params[at + node::Q_MODE] = mode;
            self.params[at + node::Q_CENTER] = q.hue_center.rem_euclid(1.0);
            self.put(at + node::Q_HUE, &q.hue_edges());
            let saturation = q.saturation.edges(Band::SATURATION);
            self.put(at + node::Q_SAT, &saturation);
            self.put(at + node::Q_LUM, &q.luminance.edges(Band::SIGNAL));
            for (i, b) in [&q.red, &q.green, &q.blue].into_iter().enumerate() {
                self.put(at + node::Q_RGB + i * 4, &b.edges(Band::SIGNAL));
            }
            if q.mode == QualifierMode::ThreeD {
                self.pack_strokes(at, q);
            }
            let f = &q.finesse;
            let tone = [f.shadow, f.midtone, f.highlight].map(|v| v - 1.0);
            self.put(at + node::Q_TONE, &tone);
            self.put(at + node::Q_LEVELS, &[f.black_clip, f.white_clip]);
            self.params[at + node::Q_IN_OUT] = f.in_out;
        }
        let windows: Vec<&Window> = c.windows.iter().filter(|w| w.enabled).collect();
        if !windows.is_empty() {
            flags |= flag::KEYED;
            let first = self.block(window::LEN * windows.len());
            self.put(at + node::WINDOWS, &[first as f32, windows.len() as f32]);
            for (i, w) in windows.iter().enumerate() {
                self.pack_window(first + i * window::LEN, w);
            }
        }
        let k = &c.key;
        if !k.is_neutral() {
            flags |= flag::KEYED;
        }
        let on = |v: bool| v as u32 as f32;
        let matte = [
            k.qualifier_gain,
            k.qualifier_offset,
            on(q.invert),
            on(k.qualifier_adds),
        ];
        self.put(at + node::KEY_QUALIFIER, &matte);
        let input = [
            k.input_gain,
            k.input_offset,
            on(k.input_invert),
            on(k.input_adds),
        ];
        self.put(at + node::KEY_INPUT, &input);
        self.put(at + node::KEY_OUTPUT, &[k.gain, k.offset, on(k.invert)]);
        flags
    }

    fn pack_strokes(&mut self, at: usize, q: &Qualifier) {
        let strokes: Vec<_> = q.key_strokes().collect();
        let first = self.block(stroke::LEN * strokes.len());
        let [steps, full] = q.key_table();
        let all = [
            first as f32,
            strokes.len() as f32,
            q.luma_round,
            steps,
            full,
        ];
        self.put(at + node::Q_STROKES, &all);
        for (i, (samples, subtract)) in strokes.into_iter().enumerate() {
            let (hull, [low, high]) = q.stroke_extent(samples);
            // Taking colors away reaches less far, as in Resolve: 10 steps of luminance
            // where adding fades over 51.
            let [near, far] = if subtract {
                [0.6335, 10.0 / 51.0]
            } else {
                [1.0; 2]
            };
            let above = q.luma_softness * far;
            let points = self.params.len() as f32;
            self.params.extend(hull.iter().flatten());
            self.put(
                first + i * stroke::LEN,
                &[
                    points,
                    hull.len() as f32,
                    subtract as u32 as f32,
                    q.tolerance,
                    q.stroke_softness(&hull) * near,
                    (low + high) * 0.5,
                    (high - low) * 0.5 + q.luma_tolerance,
                    q.luma_below(low, above),
                    above,
                ],
            );
        }
    }

    fn pack_window(&mut self, at: usize, w: &Window) {
        let [width, height] = self.size().map(|v| v as f32);
        let aspect = width / height;
        let Placed {
            center,
            size,
            rotation,
            plane,
        } = w.placed(self.frame);
        let size = size.map(|s| s.max(1e-4));
        if let Some(m) = &plane {
            self.params[at + window::BENT] = 1.0;
            self.put(at + window::PLANE, &math::to_f32(&math::inverse(m)));
        }
        let (kind, soft, outline) = match &w.shape {
            WindowShape::Linear { softness } => (0.0, *softness, Vec::new()),
            WindowShape::Circle { softness } => (1.0, [*softness; 4], Vec::new()),
            WindowShape::Polygon {
                points,
                softness,
                inside,
            } => (2.0, [*softness, *inside, 0.0, 0.0], points.clone()),
            WindowShape::Curve {
                points,
                softness,
                inside,
            } => (
                2.0,
                [*softness, *inside, 0.0, 0.0],
                curve_lines(points, size.map(|s| s * height)),
            ),
            WindowShape::Gradient { softness } => (3.0, [*softness; 4], Vec::new()),
        };
        // An outline that encloses nothing selects nothing.
        let hollow = kind == 2.0 && outline.len() < 3;
        let mode = match w.mode {
            WindowMode::Add => 0.0,
            WindowMode::Subtract => 1.0,
            WindowMode::Intersect => 2.0,
        };
        let opacity = if hollow {
            0.0
        } else {
            w.opacity.clamp(0.0, 1.0)
        };
        let kind = if hollow { 1.0 } else { kind };
        self.put(
            at + window::KIND,
            &[kind, mode, w.invert as u32 as f32, opacity],
        );
        self.put(at + window::CENTER, &[center[0] * aspect, center[1]]);
        let (sn, cs) = rotation.to_radians().sin_cos();
        self.put(at + window::COS, &[cs, sn]);
        self.put(at + window::SIZE, &size);
        self.put(at + window::SOFT, &soft);
        self.put(
            at + window::POINTS,
            &[self.params.len() as f32, outline.len() as f32],
        );
        // In perspective a pixel may cover more of the window's far side.
        let edge = if plane.is_some() { 16.0 } else { 1.0 };
        let reach = soft[0].max(edge / height) * 0.5;
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for p in &outline {
            for i in 0..2 {
                let v = p[i] * size[i];
                self.params.push(v);
                bounds[i] = bounds[i].min(v - reach);
                bounds[i + 2] = bounds[i + 2].max(v + reach);
            }
        }
        self.put(at + window::BOUNDS, &bounds);
    }
}

impl Lazy {
    fn raw(source: TexId) -> Self {
        Self {
            raw: true,
            ..Self::texture(source)
        }
    }
    fn texture(source: TexId) -> Self {
        Self {
            source,
            raw: false,
            key_from: None,
            nodes: Vec::new(),
        }
    }
    fn then(mut self, block: usize) -> Self {
        self.nodes.push(block);
        self
    }
}

/// Whether the neural noise reduction is the one that needs other frames. There have to
/// be some.
fn ai_uses_time(nr: &NoiseReduction, frames: u32) -> bool {
    nr.ai_fast && nr.ai > 0.0 && nr.blend > 0.0 && frames > DENOISE_REACH
}

fn uses_time(nr: &NoiseReduction) -> bool {
    nr.temporal_frames > 0 && (nr.temporal_luma > 0.0 || nr.temporal_chroma > 0.0) && nr.blend > 0.0
}

/// Whether there are tools that go by areas instead of pixels.
fn looks_around(c: &Corrector) -> bool {
    let p = &c.primaries;
    let used = [p.shadows, p.highlights, p.midtone_detail] != [0.0; 3];
    used && p.tone_reach > 0.0
}

/// The placement of a frame that moves in the gate: slowly to and fro, with a small
/// jump in each frame.
fn woven(sizing: &NodeSizing, weave: f32, frame: u32) -> NodeSizing {
    let mut s = sizing.clone();
    if weave <= 0.0 {
        return s;
    }
    let (i, t) = ((frame / 8) as i32, (frame % 8) as f32 / 8.0);
    let at = |i| super::point::hash3(i, 1, 0x6A7E);
    let (a, b, jump) = (
        at(i),
        at(i + 1),
        super::point::hash3(frame as i32, 2, 0x6A7E),
    );
    let t = t * t * (3.0 - 2.0 * t);
    let [x, y, turn]: [f32; 3] =
        std::array::from_fn(|k| (a[k] + (b[k] - a[k]) * t + 0.3 * jump[k]) * weave);
    s.pan += 0.004 * x;
    s.tilt += 0.006 * y;
    s.rotation += 0.12 * turn;
    s.zoom *= 1.0 + 0.012 * weave;
    s
}

/// Where a shaken camera is at a time in frames: how far to the right and down in picture
/// heights, turned in degrees, and larger by which part. Each is at most as large as its
/// setting.
fn shake_at(s: &CameraShake, time: f32) -> [f32; 4] {
    let (mut sum, mut total) = ([0.0; 4], 0.0);
    // Jolts are about three and nine times as fast.
    for (k, (speed, weight)) in [(1.0, 1.0), (3.1, 0.5 * s.jolts), (9.7, 0.3 * s.jolts)]
        .into_iter()
        .enumerate()
    {
        let t = time * speed * 2.0 / s.period.max(2.0);
        let (i, t) = (t.floor(), t - t.floor());
        let t = t * t * (3.0 - 2.0 * t);
        let at = |i: i32| {
            let [x, y, turn] = super::point::hash3(i, 2 * k as i32, s.seed ^ 0x54AE);
            let [zoom, ..] = super::point::hash3(i, 2 * k as i32 + 1, s.seed ^ 0x54AE);
            [x, y, turn, zoom].map(|v| 2.0 * v)
        };
        let (a, b) = (at(i as i32), at(i as i32 + 1));
        for (c, sum) in sum.iter_mut().enumerate() {
            *sum += weight * (a[c] + (b[c] - a[c]) * t);
        }
        total += weight;
    }
    let most = [s.pan, s.tilt, s.roll, s.zoom];
    std::array::from_fn(|c| sum[c] / total * most[c])
}

fn shaken(sizing: &NodeSizing, s: &CameraShake, time: f32, size: [u32; 2]) -> NodeSizing {
    let mut out = sizing.clone();
    if !s.is_active() {
        return out;
    }
    let [width, height] = size.map(|s| s as f32);
    let [x, y, turn, zoom] = shake_at(s, time);
    out.pan += x * height / width;
    out.tilt += y;
    out.rotation += turn;
    out.zoom *= 1.0 + zoom;
    if s.cover {
        // The farthest corner has to stay inside of the turned and moved picture, whose
        // outermost pixels are mixed with what is beyond.
        let sin = s.roll.to_radians().sin();
        let wide = 1.0 + 2.0 * s.pan * height / width;
        let high = 1.0 + 2.0 * s.tilt;
        let across = wide + high * height / width * sin;
        let down = high + wide * width / height * sin;
        let edge = 1.0 + 3.0 / width.min(height);
        out.zoom *= across.max(down) * edge / (1.0 - s.zoom.min(0.9));
    }
    out
}

/// The way of a shaken camera while its shutter is open. It is short enough to be straight.
fn way_of_shake(s: &CameraShake, time: f32) -> CameraBlur {
    let [from, to] = [-0.5, 0.5].map(|t| shake_at(s, time + t * s.shutter));
    let (x, y) = (to[0] - from[0], to[1] - from[1]);
    CameraBlur {
        length: x.hypot(y),
        angle: (-y).atan2(x).to_degrees(),
        zoom: (1.0 + to[3]) / (1.0 + from[3]) - 1.0,
        roll: to[2] - from[2],
        ..CameraBlur::default()
    }
}

fn pops(c: &Corrector) -> bool {
    c.contrast_pop.amount != 0.0 && c.contrast_pop.size > 0.0
}

/// Whether the node itself limits what it changes to a part of the picture.
fn selects(c: &Corrector) -> bool {
    c.qualifier.enabled || c.windows.iter().any(|w| w.enabled)
}

fn is_spatial(c: &Corrector) -> bool {
    let nr = &c.noise_reduction;
    looks_around(c)
        || pops(c)
        || c.texture.is_active()
        || !c.sizing.is_neutral()
        || c.repair.bands > 0.0
        || c.repair.dirt > 0.0
        || c.repair.flicker > 0.0
        || c.blur.detail().is_some()
        || c.blur.blur.iter().any(|&r| r > 0.0)
        || c.skin.amount > 0.0
        || c.halos.is_active()
        || c.original_detail.is_active()
        || c.dehaze.amount != 0.0
        || c.patch.enabled
        || c.lens_blur.radius > 0.0
        || c.camera_blur.is_active()
        || c.camera_shake.is_active()
        || c.distort.is_active()
        || c.stylize.is_active()
        || c.trails.is_active()
        || c.prism.is_active()
        || c.gate.enabled
        || c.sky.is_active()
        || c.damage.is_active()
        || c.tv.enabled
        || c.compression.enabled
        || c.mosaic.size > 0.0
        || c.glow.amount > 0.0
        || c.rays.amount > 0.0
        || c.starburst.amount > 0.0
        || c.reflections.amount > 0.0
        || c.flare.amount > 0.0
        || c.mist.amount > 0.0
        || c.film.weave > 0.0
        || c.motion_blur.shutter > 0.0
        || c.relight.enabled
        || ((nr.luma > 0.0 || nr.chroma > 0.0 || nr.ai > 0.0) && nr.blend > 0.0)
        || uses_time(nr)
        || (c.qualifier.enabled && c.qualifier.finesse.is_spatial())
}

/// Cosine and sine of the turn, saturation, density and vibrance of the slice at a
/// hue in degrees. Two neighbouring vectors share every hue.
fn slice_at(s: &ColorSlice, hue: f32) -> [f32; 5] {
    let vectors = s.vectors();
    let n = vectors.len();
    let center = |i: usize| SLICE_CENTERS[i] + vectors[i].center.clamp(-10.0, 10.0);
    let of = |v: &SliceVector| {
        let density = s.density + v.density;
        let (sn, cs) = (s.hue + v.hue).to_radians().sin_cos();
        [
            cs,
            sn,
            (s.saturation + v.saturation - 1.0).max(0.0),
            // Dye saturates, so more of it deepens a color less and less.
            density.max(0.0) / (1.5 * density.max(0.0) + 0.3),
            1.0 + 0.2 * (-density).max(0.0),
        ]
    };
    for i in 0..n {
        let j = (i + 1) % n;
        let width = (center(j) - center(i)).rem_euclid(360.0);
        let along = (hue - center(i)).rem_euclid(360.0);
        if along < width {
            let w = (along / width * std::f32::consts::FRAC_PI_2).sin().powi(2);
            let (a, b) = (of(vectors[i]), of(vectors[j]));
            return std::array::from_fn(|k| math::mix(a[k], b[k], w));
        }
    }
    of(vectors[0])
}

/// Catmull–Rom surface through the values of a grid.
fn smooth(at: impl Fn(i64, i64) -> f32, x: f32, y: f32) -> f32 {
    let cubic = |p: [f32; 4], t: f32| {
        p[1] + 0.5
            * t
            * (p[2] - p[0]
                + t * (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3]
                    + t * (3.0 * (p[1] - p[2]) + p[3] - p[0])))
    };
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let rows = std::array::from_fn(|r| {
        let row = std::array::from_fn(|c| at(x0 - 1 + c as i64, y0 - 1 + r as i64));
        cubic(row, x - x0 as f32)
    });
    cubic(rows, y - y0 as f32)
}

/// Movement of chroma and luma over a fine table, luma running fastest.
fn bake_axis(w: &AxisWarp) -> Vec<f32> {
    let (cn, ln) = (AxisWarp::COLUMNS as i64 - 1, AxisWarp::ROWS as i64 - 1);
    let mut grid = vec![[0.0f32; 2]; ((cn + 1) * (ln + 1)) as usize];
    for p in &w.points {
        if p.chroma as i64 <= cn && p.luma as i64 <= ln {
            grid[p.chroma as usize * (ln as usize + 1) + p.luma as usize] = [p.dx, p.dy];
        }
    }
    let at = |c: i64, l: i64| grid[(c.clamp(0, cn) * (ln + 1) + l.clamp(0, ln)) as usize];
    let step = |i: usize, n: i64| i as f32 / (AXIS_GRID - 1) as f32 * n as f32;
    let mut out = Vec::with_capacity(AXIS_GRID * AXIS_GRID * 2);
    for i in 0..AXIS_GRID {
        for j in 0..AXIS_GRID {
            for k in 0..2 {
                out.push(smooth(|c, l| at(c, l)[k], step(i, cn), step(j, ln)));
            }
        }
    }
    out
}

/// Spread the moved grid points over a fine polar table with a smooth surface.
fn bake_warp(w: &ColorWarper) -> Vec<f32> {
    let (hn, sn) = (
        w.hue_steps.clamp(3, 64) as usize,
        w.sat_steps.clamp(1, 32) as usize,
    );
    let mut grid = vec![[0.0f32; 3]; hn * (sn + 1)];
    for p in &w.points {
        // The center is shared by every hue and stays put.
        if (p.hue as usize) < hn && (1..=sn).contains(&(p.sat as usize)) {
            grid[p.hue as usize * (sn + 1) + p.sat as usize] = [p.dx, p.dy, p.lum];
        }
    }
    let at = |h: i64, s: i64| {
        let h = h.rem_euclid(hn as i64) as usize;
        grid[h * (sn + 1) + s.clamp(0, sn as i64) as usize]
    };
    let mut out = Vec::with_capacity(WARP_HUES * WARP_SATS * 3);
    for i in 0..WARP_HUES {
        let h = i as f32 / WARP_HUES as f32 * hn as f32;
        for j in 0..WARP_SATS {
            let s = j as f32 / (WARP_SATS - 1) as f32 * sn as f32;
            for k in 0..3 {
                out.push(smooth(|h, s| at(h, s)[k], h, s));
            }
        }
    }
    out
}

/// Closed Bézier outline to line segments.
/// Offsets must be exactly representable in the `f32` parameter buffer.
const _: () = assert!(block::node::LEN * 1024 < 1 << 24);
