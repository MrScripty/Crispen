//! Load a picture, grade it and write the result:
//! `cargo run --example grade -- in.exr out.tif`

use crispen::{NodePlacement, Session, Target};
use serde_json::json;

fn main() -> crispen::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        eprintln!("usage: grade INPUT OUTPUT");
        std::process::exit(2);
    };
    let mut session = Session::new();
    let clip = session.import(input.as_ref(), None)?;
    let grade = Target::clip(clip);

    // Every clip starts with one node, number 1.
    session.auto_balance(grade, 1, 0)?;
    let look = json!({"primaries": {"contrast": 1.15, "saturation": 1.1}});
    session.set_params(grade, 1, &look, None)?;

    // A second node darkens everything outside an oval.
    let vignette = session.add_node(grade, Some(1), NodePlacement::After)?;
    session.edit_node(grade, vignette, None, |c| {
        c.hdr.global.exposure = -0.7;
        c.windows.push(crispen::core::grade::Window {
            shape: crispen::core::grade::WindowShape::Circle { softness: 0.5 },
            size: [0.75, 0.45],
            invert: true,
            ..Default::default()
        });
    })?;
    session.export_frame(clip, 0, output.as_ref(), None, false)
}
