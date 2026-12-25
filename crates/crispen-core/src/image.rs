//! In-memory images.

/// Interleaved RGBA `f32` pixels in whatever encoding the file carried.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0, 0.0, 0.0, 1.0]; width as usize * height as usize],
        }
    }

    /// `None` when the pixel count does not match the dimensions.
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<[f32; 4]>) -> Option<Self> {
        (width > 0 && height > 0 && pixels.len() == width as usize * height as usize).then_some(
            Self {
                width,
                height,
                pixels,
            },
        )
    }

    pub fn from_fn(width: u32, height: u32, f: impl Fn(u32, u32) -> [f32; 4]) -> Self {
        let pixels = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y));
        Self {
            width,
            height,
            pixels: pixels.collect(),
        }
    }

    #[inline]
    pub fn at(&self, x: u32, y: u32) -> [f32; 4] {
        self.pixels[y as usize * self.width as usize + x as usize]
    }

    /// Pixel at signed coordinates, repeating the border.
    #[inline]
    pub fn clamped(&self, x: i32, y: i32) -> [f32; 4] {
        self.at(
            x.clamp(0, self.width as i32 - 1) as u32,
            y.clamp(0, self.height as i32 - 1) as u32,
        )
    }

    /// Pixel at signed coordinates, with the mirror image of the picture around it.
    #[inline]
    pub fn mirrored(&self, x: i32, y: i32) -> [f32; 4] {
        let fold = |v: i32, side: u32| {
            if v < 0 {
                -1 - v
            } else {
                v.min(2 * side as i32 - 1 - v)
            }
        };
        self.clamped(fold(x, self.width), fold(y, self.height))
    }

    /// Bilinear sample at continuous pixel coordinates (centers at `.5`).
    #[inline]
    pub fn bilinear(&self, x: f32, y: f32) -> [f32; 4] {
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i32, y0 as i32);
        let (a, b) = (self.clamped(x0, y0), self.clamped(x0 + 1, y0));
        let (c, d) = (self.clamped(x0, y0 + 1), self.clamped(x0 + 1, y0 + 1));
        std::array::from_fn(|i| {
            let top = a[i] + (b[i] - a[i]) * tx;
            let bottom = c[i] + (d[i] - c[i]) * tx;
            top + (bottom - top) * ty
        })
    }

    /// Area-averaged reduction to fit inside `max_w`×`max_h`; never enlarges.
    pub fn fit_within(&self, max_w: u32, max_h: u32) -> Image {
        let scale = (max_w as f64 / self.width as f64).min(max_h as f64 / self.height as f64);
        if scale >= 1.0 {
            return self.clone();
        }
        let w = ((self.width as f64 * scale).round() as u32).max(1);
        let h = ((self.height as f64 * scale).round() as u32).max(1);
        Image::from_fn(w, h, |x, y| {
            let span = |i: u32, n: u32, src: u32| {
                let a = i as u64 * src as u64 / n as u64;
                let b = ((i as u64 + 1) * src as u64).div_ceil(n as u64);
                (a as u32, (b as u32).clamp(a as u32 + 1, src))
            };
            let ((x0, x1), (y0, y1)) = (span(x, w, self.width), span(y, h, self.height));
            let mut sum = [0.0f32; 4];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = self.at(sx, sy);
                    for c in 0..4 {
                        sum[c] += p[c];
                    }
                }
            }
            sum.map(|s| s / ((x1 - x0) * (y1 - y0)) as f32)
        })
    }
}
