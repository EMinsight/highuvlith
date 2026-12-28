//! Windowless capture (`--offscreen FILE.png`).
//!
//! Drives a bare [`egui::Context`] with synthetic [`egui::RawInput`] frames,
//! runs the very same [`LithApp::ui`] the window runs, tessellates the final
//! frame with egui's own tessellator and rasterises the resulting triangle
//! meshes on the CPU. No window, event loop, GPU surface or display
//! connection is involved: nothing here touches `eframe`'s native
//! integration, winit or the graphics stack, so the capture cannot appear on
//! (or steal) the screen, and it is deterministic for a given input.
//!
//! The rasteriser follows the egui-wgpu / egui_glow fragment pipeline for a
//! gamma-space framebuffer: vertex colours are premultiplied sRGB, textures
//! are filtered in linear space and re-encoded to gamma, the two are
//! multiplied, and blending is premultiplied `One, OneMinusSrcAlpha`. Pixels
//! are sampled at their centres with the top-left fill rule, so meshes that
//! share an edge never blend twice. Dithering (optional in egui backends) is
//! not applied.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use eframe::egui::{
    self,
    epaint::{ClippedPrimitive, ImageData, Primitive, TextureId},
    Color32, TextureFilter, TextureOptions, TextureWrapMode,
};

use crate::app::{LithApp, StartOptions};

/// What to render and how.
pub struct OffscreenOptions {
    /// Logical size in points.
    pub size: [f32; 2],
    /// Physical pixels per point (2.0 = a "Retina" capture).
    pub pixels_per_point: f32,
    /// Light or dark visuals.
    pub theme: egui::Theme,
    /// Frames to run after the view's computations finished (layout settles,
    /// collapsing animations complete).
    pub settle_frames: u32,
    /// Give up after this long.
    pub timeout: Duration,
}

impl Default for OffscreenOptions {
    fn default() -> Self {
        Self {
            size: [1500.0, 835.0],
            pixels_per_point: 2.0,
            theme: egui::Theme::Dark,
            settle_frames: 12,
            timeout: Duration::from_secs(600),
        }
    }
}

/// An RGBA8 image (straight alpha; always opaque here).
pub struct Rendered {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Build the app from `start`, render it without a window and save a PNG.
pub fn render_to_png(
    start: StartOptions,
    opts: &OffscreenOptions,
    path: &Path,
) -> Result<(), String> {
    let mut app = LithApp::new(start);
    let img = render_app(&mut app, opts)?;
    crate::png::write_rgba(path, img.width, img.height, &img.rgba)?;
    eprintln!(
        "saved offscreen render {} ({}x{} px, {:?} theme, no window)",
        path.display(),
        img.width,
        img.height,
        opts.theme
    );
    Ok(())
}

/// Run frames until the visible view has its result, then rasterise the last frame.
pub fn render_app(app: &mut LithApp, opts: &OffscreenOptions) -> Result<Rendered, String> {
    let ctx = egui::Context::default();
    crate::widgets::apply_style(&ctx);
    ctx.set_theme(opts.theme);
    let mut textures = Textures::default();
    let started = Instant::now();
    let dt = 1.0 / 60.0;
    let mut frame: u64 = 0;
    let mut settle = opts.settle_frames;
    loop {
        let raw = raw_input(opts, frame as f64 * dt as f64, dt);
        let out = ctx.run(raw, |c| app.ui(c));
        textures.apply_set(&out.textures_delta.set);
        frame += 1;
        let ready = app.view_has_result() && !app.view_busy();
        if ready {
            if settle == 0 {
                let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
                let img = rasterise(&prims, &textures, opts, &ctx.style().visuals)?;
                return Ok(img);
            }
            settle -= 1;
        } else {
            if started.elapsed() > opts.timeout {
                return Err(format!(
                    "the view did not finish computing within {:?}",
                    opts.timeout
                ));
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        textures.apply_free(&out.textures_delta.free);
    }
}

fn raw_input(opts: &OffscreenOptions, time: f64, dt: f32) -> egui::RawInput {
    let mut raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(opts.size[0], opts.size[1]),
        )),
        time: Some(time),
        predicted_dt: dt,
        focused: true,
        system_theme: Some(opts.theme),
        max_texture_side: Some(8192),
        ..Default::default()
    };
    raw.viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .native_pixels_per_point = Some(opts.pixels_per_point);
    raw
}

// ---------------------------------------------------------------------------
// Texture store
// ---------------------------------------------------------------------------

struct Texture {
    size: [usize; 2],
    /// Premultiplied sRGBA texels.
    texels: Vec<Color32>,
    options: TextureOptions,
}

#[derive(Default)]
struct Textures {
    map: HashMap<TextureId, Texture>,
}

impl Textures {
    fn apply_set(&mut self, set: &[(TextureId, egui::epaint::ImageDelta)]) {
        for (id, delta) in set {
            let (size, texels): ([usize; 2], Vec<Color32>) = match &delta.image {
                ImageData::Color(img) => (img.size, img.pixels.clone()),
                ImageData::Font(font) => (font.size, font.srgba_pixels(None).collect()),
            };
            match delta.pos {
                None => {
                    self.map.insert(
                        *id,
                        Texture {
                            size,
                            texels,
                            options: delta.options,
                        },
                    );
                }
                Some([x0, y0]) => {
                    if let Some(tex) = self.map.get_mut(id) {
                        for y in 0..size[1] {
                            for x in 0..size[0] {
                                let (tx, ty) = (x0 + x, y0 + y);
                                if tx < tex.size[0] && ty < tex.size[1] {
                                    tex.texels[ty * tex.size[0] + tx] = texels[y * size[0] + x];
                                }
                            }
                        }
                        tex.options = delta.options;
                    }
                }
            }
        }
    }

    fn apply_free(&mut self, free: &[TextureId]) {
        for id in free {
            self.map.remove(id);
        }
    }
}

/// sRGB byte → linear, as the GPU's `*UnormSrgb` decode.
fn srgb_to_linear_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        let c = i as f32 / 255.0;
        *v = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
}

fn linear_to_gamma(c: f32) -> f32 {
    if c < 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn wrap(i: i64, n: usize, mode: TextureWrapMode) -> usize {
    let n = n as i64;
    let j = match mode {
        TextureWrapMode::ClampToEdge => i.clamp(0, n - 1),
        TextureWrapMode::Repeat => i.rem_euclid(n),
        TextureWrapMode::MirroredRepeat => {
            let p = i.rem_euclid(2 * n);
            if p < n {
                p
            } else {
                2 * n - 1 - p
            }
        }
    };
    j as usize
}

impl Texture {
    /// Sample at normalized `uv` with the texture's filter; returns gamma-space
    /// premultiplied RGBA in 0..1 (what the fragment shader calls `tex_gamma`).
    fn sample(&self, u: f32, v: f32, minify: bool, lut: &[f32; 256]) -> [f32; 4] {
        let [w, h] = self.size;
        let filter = if minify {
            self.options.minification
        } else {
            self.options.magnification
        };
        let mode = self.options.wrap_mode;
        let to_f = |c: Color32| {
            [
                c.r() as f32 / 255.0,
                c.g() as f32 / 255.0,
                c.b() as f32 / 255.0,
                c.a() as f32 / 255.0,
            ]
        };
        match filter {
            TextureFilter::Nearest => {
                let x = wrap((u * w as f32).floor() as i64, w, mode);
                let y = wrap((v * h as f32).floor() as i64, h, mode);
                to_f(self.texels[y * w + x])
            }
            TextureFilter::Linear => {
                let fx = u * w as f32 - 0.5;
                let fy = v * h as f32 - 0.5;
                let x0 = fx.floor();
                let y0 = fy.floor();
                let (ax, ay) = (fx - x0, fy - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                let xs = [wrap(x0, w, mode), wrap(x0 + 1, w, mode)];
                let ys = [wrap(y0, h, mode), wrap(y0 + 1, h, mode)];
                let t = [
                    self.texels[ys[0] * w + xs[0]],
                    self.texels[ys[0] * w + xs[1]],
                    self.texels[ys[1] * w + xs[0]],
                    self.texels[ys[1] * w + xs[1]],
                ];
                if t[1] == t[0] && t[2] == t[0] && t[3] == t[0] {
                    return to_f(t[0]);
                }
                let wts = [
                    (1.0 - ax) * (1.0 - ay),
                    ax * (1.0 - ay),
                    (1.0 - ax) * ay,
                    ax * ay,
                ];
                let mut lin = [0.0f32; 4];
                for (c, wt) in t.iter().zip(wts) {
                    lin[0] += wt * lut[c.r() as usize];
                    lin[1] += wt * lut[c.g() as usize];
                    lin[2] += wt * lut[c.b() as usize];
                    lin[3] += wt * (c.a() as f32 / 255.0);
                }
                [
                    linear_to_gamma(lin[0]),
                    linear_to_gamma(lin[1]),
                    linear_to_gamma(lin[2]),
                    lin[3],
                ]
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rasteriser
// ---------------------------------------------------------------------------

fn rasterise(
    prims: &[ClippedPrimitive],
    textures: &Textures,
    opts: &OffscreenOptions,
    visuals: &egui::Visuals,
) -> Result<Rendered, String> {
    let ppp = opts.pixels_per_point;
    let width = (opts.size[0] * ppp).round() as usize;
    let height = (opts.size[1] * ppp).round() as usize;
    let clear = visuals.panel_fill;
    let mut fb: Vec<[f32; 4]> = vec![
        [
            clear.r() as f32 / 255.0,
            clear.g() as f32 / 255.0,
            clear.b() as f32 / 255.0,
            1.0,
        ];
        width * height
    ];
    let lut = srgb_to_linear_lut();
    let mut skipped_callbacks = 0usize;
    for prim in prims {
        let mesh = match &prim.primitive {
            Primitive::Mesh(m) => m,
            Primitive::Callback(_) => {
                skipped_callbacks += 1;
                continue;
            }
        };
        let tex = textures
            .map
            .get(&mesh.texture_id)
            .ok_or_else(|| format!("mesh uses unknown texture {:?}", mesh.texture_id))?;
        // Scissor rectangle, rounded as egui-wgpu does.
        let cr = prim.clip_rect;
        let cx0 = ((cr.min.x * ppp).round().max(0.0) as usize).min(width);
        let cy0 = ((cr.min.y * ppp).round().max(0.0) as usize).min(height);
        let cx1 = ((cr.max.x * ppp).round().max(0.0) as usize).min(width);
        let cy1 = ((cr.max.y * ppp).round().max(0.0) as usize).min(height);
        if cx0 >= cx1 || cy0 >= cy1 {
            continue;
        }
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v = [
                &mesh.vertices[tri[0] as usize],
                &mesh.vertices[tri[1] as usize],
                &mesh.vertices[tri[2] as usize],
            ];
            draw_triangle(&mut fb, width, [cx0, cy0, cx1, cy1], v, ppp, tex, &lut);
        }
    }
    if skipped_callbacks > 0 {
        eprintln!("offscreen: skipped {skipped_callbacks} paint callback(s) (not supported)");
    }
    let mut rgba = Vec::with_capacity(width * height * 4);
    for px in &fb {
        for c in &px[..3] {
            rgba.push((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        rgba.push(255);
    }
    Ok(Rendered {
        width: width as u32,
        height: height as u32,
        rgba,
    })
}

fn color_f(c: Color32) -> [f32; 4] {
    [
        c.r() as f32 / 255.0,
        c.g() as f32 / 255.0,
        c.b() as f32 / 255.0,
        c.a() as f32 / 255.0,
    ]
}

#[allow(clippy::too_many_arguments)]
fn draw_triangle(
    fb: &mut [[f32; 4]],
    width: usize,
    clip: [usize; 4],
    v: [&egui::epaint::Vertex; 3],
    ppp: f32,
    tex: &Texture,
    lut: &[f32; 256],
) {
    let mut p = [
        [
            v[0].pos.x as f64 * ppp as f64,
            v[0].pos.y as f64 * ppp as f64,
        ],
        [
            v[1].pos.x as f64 * ppp as f64,
            v[1].pos.y as f64 * ppp as f64,
        ],
        [
            v[2].pos.x as f64 * ppp as f64,
            v[2].pos.y as f64 * ppp as f64,
        ],
    ];
    let mut order = [0usize, 1, 2];
    let edge = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut area = edge(p[0], p[1], p[2]);
    if area == 0.0 || !area.is_finite() {
        return;
    }
    if area < 0.0 {
        p.swap(1, 2);
        order.swap(1, 2);
        area = -area;
    }
    let col = [
        color_f(v[order[0]].color),
        color_f(v[order[1]].color),
        color_f(v[order[2]].color),
    ];
    let uv = [
        [v[order[0]].uv.x, v[order[0]].uv.y],
        [v[order[1]].uv.x, v[order[1]].uv.y],
        [v[order[2]].uv.x, v[order[2]].uv.y],
    ];
    // Minification: texels per pixel > 1 along the larger axis.
    let minify = {
        let du = (uv[1][0] - uv[0][0]).abs().max((uv[2][0] - uv[0][0]).abs()) * tex.size[0] as f32;
        let dx = ((p[1][0] - p[0][0]).abs().max((p[2][0] - p[0][0]).abs())) as f32;
        let dv = (uv[1][1] - uv[0][1]).abs().max((uv[2][1] - uv[0][1]).abs()) * tex.size[1] as f32;
        let dy = ((p[1][1] - p[0][1]).abs().max((p[2][1] - p[0][1]).abs())) as f32;
        (dx > 0.0 && du > dx * 1.0001) || (dy > 0.0 && dv > dy * 1.0001)
    };
    let top_left = |a: [f64; 2], b: [f64; 2]| {
        let dy = b[1] - a[1];
        let dx = b[0] - a[0];
        (dy == 0.0 && dx > 0.0) || dy < 0.0
    };
    let tl = [
        top_left(p[1], p[2]),
        top_left(p[2], p[0]),
        top_left(p[0], p[1]),
    ];
    let min_x = p.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
    let max_x = p.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max);
    let min_y = p.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min);
    let max_y = p.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max);
    let x0 = ((min_x - 0.5).floor().max(clip[0] as f64)) as usize;
    let x1 = ((max_x + 0.5).ceil().min(clip[2] as f64)) as usize;
    let y0 = ((min_y - 0.5).floor().max(clip[1] as f64)) as usize;
    let y1 = ((max_y + 0.5).ceil().min(clip[3] as f64)) as usize;
    let inv_area = 1.0 / area;
    for y in y0..y1 {
        let py = y as f64 + 0.5;
        for x in x0..x1 {
            let px = x as f64 + 0.5;
            let q = [px, py];
            let w0 = edge(p[1], p[2], q);
            let w1 = edge(p[2], p[0], q);
            let w2 = edge(p[0], p[1], q);
            let inside = |w: f64, t: bool| w > 0.0 || (w == 0.0 && t);
            if !(inside(w0, tl[0]) && inside(w1, tl[1]) && inside(w2, tl[2])) {
                continue;
            }
            let b = [
                (w0 * inv_area) as f32,
                (w1 * inv_area) as f32,
                (w2 * inv_area) as f32,
            ];
            let mut c = [0.0f32; 4];
            for k in 0..4 {
                c[k] = b[0] * col[0][k] + b[1] * col[1][k] + b[2] * col[2][k];
            }
            let u = b[0] * uv[0][0] + b[1] * uv[1][0] + b[2] * uv[2][0];
            let vv = b[0] * uv[0][1] + b[1] * uv[1][1] + b[2] * uv[2][1];
            let t = tex.sample(u, vv, minify, lut);
            let src = [c[0] * t[0], c[1] * t[1], c[2] * t[2], c[3] * t[3]];
            if src[3] <= 0.0 && src[0] <= 0.0 && src[1] <= 0.0 && src[2] <= 0.0 {
                continue;
            }
            let d = &mut fb[y * width + x];
            let k = 1.0 - src[3];
            d[0] = src[0] + d[0] * k;
            d[1] = src[1] + d[1] * k;
            d[2] = src[2] + d[2] * k;
            d[3] = src[3] + d[3] * k;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(theme: egui::Theme) -> OffscreenOptions {
        OffscreenOptions {
            size: [64.0, 32.0],
            pixels_per_point: 2.0,
            theme,
            settle_frames: 2,
            timeout: Duration::from_secs(5),
        }
    }

    /// Render an arbitrary UI closure through the same path as the app.
    fn render_ui(o: &OffscreenOptions, mut f: impl FnMut(&egui::Context)) -> Rendered {
        let ctx = egui::Context::default();
        ctx.set_theme(o.theme);
        let mut textures = Textures::default();
        let mut last = None;
        for frame in 0..3 {
            let out = ctx.run(raw_input(o, frame as f64 / 60.0, 1.0 / 60.0), &mut f);
            textures.apply_set(&out.textures_delta.set);
            last = Some(ctx.tessellate(out.shapes, out.pixels_per_point));
            textures.apply_free(&out.textures_delta.free);
        }
        rasterise(&last.unwrap(), &textures, o, &ctx.style().visuals).unwrap()
    }

    fn px(img: &Rendered, x: usize, y: usize) -> [u8; 4] {
        let i = (y * img.width as usize + x) * 4;
        img.rgba[i..i + 4].try_into().unwrap()
    }

    #[test]
    fn opaque_rect_is_exact_and_edges_do_not_double_blend() {
        let o = opts(egui::Theme::Dark);
        let fill = Color32::from_rgb(200, 40, 90);
        let half = Color32::from_rgba_unmultiplied(255, 255, 255, 128);
        let img = render_ui(&o, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let p = ui.painter();
                p.rect_filled(
                    egui::Rect::from_min_max([4.0, 4.0].into(), [20.0, 20.0].into()),
                    0.0,
                    fill,
                );
                // Two half-transparent rects sharing the edge x = 40: no seam.
                p.rect_filled(
                    egui::Rect::from_min_max([30.0, 4.0].into(), [40.0, 20.0].into()),
                    0.0,
                    half,
                );
                p.rect_filled(
                    egui::Rect::from_min_max([40.0, 4.0].into(), [50.0, 20.0].into()),
                    0.0,
                    half,
                );
            });
        });
        assert_eq!((img.width, img.height), (128, 64));
        assert_eq!(px(&img, 20, 20), [200, 40, 90, 255]);
        // Pixels either side of the shared edge (x = 80 px) are identical.
        assert_eq!(px(&img, 79, 20), px(&img, 80, 20));
        assert_eq!(px(&img, 70, 20), px(&img, 90, 20));
        // Background is the theme's panel fill.
        let bg = egui::Visuals::dark().panel_fill;
        assert_eq!(px(&img, 126, 62), [bg.r(), bg.g(), bg.b(), 255]);
    }

    #[test]
    fn text_is_drawn_and_theme_switches_the_background() {
        let mut dark_ink = 0;
        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            let o = opts(theme);
            let img = render_ui(&o, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.label("Contrast 0.4494");
                });
            });
            let bg = match theme {
                egui::Theme::Dark => egui::Visuals::dark().panel_fill,
                egui::Theme::Light => egui::Visuals::light().panel_fill,
            };
            assert_eq!(px(&img, 127, 63), [bg.r(), bg.g(), bg.b(), 255]);
            let differing = img
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|c| c[..3] != [bg.r(), bg.g(), bg.b()])
                .count();
            assert!(differing > 100, "{theme:?}: only {differing} glyph pixels");
            if theme == egui::Theme::Dark {
                dark_ink = differing;
            }
        }
        assert!(dark_ink > 0);
    }

    #[test]
    fn source_tab_renders_without_a_window() {
        let start = StartOptions {
            preset: crate::sources::PresetId::from_cli_name("ssmb"),
            tab: Some(crate::ui_state::Tab::Source),
            ..Default::default()
        };
        let mut app = LithApp::new(start);
        let o = OffscreenOptions {
            size: [400.0, 300.0],
            pixels_per_point: 1.0,
            theme: egui::Theme::Light,
            settle_frames: 2,
            timeout: Duration::from_secs(120),
        };
        let img = render_app(&mut app, &o).unwrap();
        assert_eq!((img.width, img.height), (400, 300));
        let distinct: std::collections::HashSet<&[u8]> =
            img.rgba.as_chunks::<4>().0.iter().map(|c| &c[..]).collect();
        assert!(
            distinct.len() > 20,
            "a real UI has many colours, got {}",
            distinct.len()
        );
    }
}
