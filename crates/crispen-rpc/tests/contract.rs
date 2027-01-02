//! The interface as a separate program sees it: a real server process, real
//! sockets and pipes.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use base64::Engine as _;
use crispen::core::ColorSpace;
use crispen::io::{PixelBuffer, StillFormat, load, save};
use crispen_rpc::{RpcError, call};
use serde_json::{Value, json};

struct Running {
    child: Child,
    port: u16,
    dir: PathBuf,
}

impl Running {
    fn start(name: &str) -> Self {
        Self::with_models(name, None)
    }
    /// Without `models`, there is no object model.
    fn with_models(name: &str, models: Option<std::ffi::OsString>) -> Self {
        let dir = std::env::temp_dir().join(format!("crispen-rpc-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_crispen-rpc"))
            .args(["serve", "--port", "0"])
            .env("OFX_PLUGIN_PATH", &dir)
            .env("CRISPEN_MODELS", models.unwrap_or(dir.clone().into()))
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let port = line
            .trim()
            .rsplit(':')
            .next()
            .unwrap()
            .parse()
            .expect("the ready line ends in the port");
        Self { child, port, dir }
    }
    fn ok(&self, method: &str, params: Value) -> Value {
        call(self.port, method, &params).unwrap_or_else(|e| panic!("{method}: {e:?}"))
    }
    fn err(&self, method: &str, params: Value) -> RpcError {
        call(self.port, method, &params).expect_err(method)
    }
    /// A picture with a red and a grey half.
    fn picture(&self) -> PathBuf {
        let path = self.dir.join("in.png");
        let px = (0..200 * 100).map(|i| {
            if i % 200 < 100 {
                [180, 60, 50, 255]
            } else {
                [120, 120, 120, 255]
            }
        });
        save(
            &path,
            StillFormat::Png8,
            200,
            100,
            &PixelBuffer::U8(px.collect()),
            ColorSpace::SRGB,
        )
        .unwrap();
        path
    }
    fn raw(&self, request: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        s.write_all(request.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn decode(dir: &std::path::Path, v: &Value) -> crispen::core::Image {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(v["data"].as_str().unwrap())
        .unwrap();
    let path = dir.join("seen.png");
    std::fs::write(&path, bytes).unwrap();
    load(&path).unwrap().to_image()
}

/// The right half of the picture is almost exactly middle grey.
#[test]
fn false_color_tells_how_a_shot_is_exposed() {
    let r = Running::start("bands");
    let clip = r.ok("import_media", json!({"path": r.picture()}))["clip"].clone();
    let exposure = |view: &str| {
        let ask = json!({"clip": clip, "view": view, "false_color": "exposure",
            "region": [0.5, 0.0, 0.5, 1.0]});
        let v = r.ok("view_frame", ask);
        let bands = v["false_color"]["bands"].as_array().unwrap().clone();
        let all: f64 = bands.iter().map(|b| b["share"].as_f64().unwrap()).sum();
        assert!((all - 1.0).abs() < 1e-5);
        let most = bands.iter().find(|b| b["share"].as_f64() > Some(0.99));
        let most = most.expect("one color").clone();
        let [red, green, blue, _] = decode(&r.dir, &v).at(50, 50);
        let hex = [red, green, blue].map(|v| format!("{:02x}", (v * 255.0).round() as u8));
        assert_eq!(most["color"], format!("#{}", hex.concat()));
        [&most["from"], &most["to"]].map(|v| v.as_f64().unwrap())
    };
    assert_eq!(exposure("final"), [-0.5, 0.5]);
    r.ok(
        "adjust_node",
        json!({"clip": clip, "params": {"hdr": {"global": {"exposure": 2.0}}}}),
    );
    assert_eq!(exposure("final"), [1.5, 2.5]);
    assert_eq!(exposure("ungraded"), [-0.5, 0.5]);
    let levels =
        json!({"clip": clip, "view": "ungraded", "false_color": "levels", "compare": true});
    let v = r.ok("view_frame", levels);
    let share = v["false_color"]["bands"][4]["share"].as_f64();
    assert!(share >= Some(0.49), "47 percent is left grey: {share:?}");
    let e = r.err(
        "view_frame",
        json!({"clip": clip, "view": "matte", "false_color": "levels"}),
    );
    assert!(e.message.contains("false_color"), "{}", e.message);
}

#[test]
fn the_first_change_of_an_empty_grade_adds_its_node() {
    let r = Running::start("first-node");
    let clip = r.ok("import_media", json!({"path": r.picture()}))["clip"].clone();
    r.ok("update_clip", json!({"clip": clip, "group": "day"}));
    let grey = |scope: &str, node: u32| {
        json!({"clip": clip, "scope": scope, "node": node,
            "params": {"primaries": {"saturation": 0.0}}})
    };
    let nodes = |scope: &str| {
        let grade = r.ok("get_grade", json!({"clip": clip, "scope": scope}));
        grade["nodes"].as_array().unwrap().len()
    };
    for scope in ["group-pre", "group-post", "timeline"] {
        assert_eq!(nodes(scope), 0);
        // Another node is a mistake, and so is a value that is refused.
        let e = r.err("adjust_node", grey(scope, 2));
        assert!(e.message.contains("no nodes yet"), "{}", e.message);
        let mut wrong = grey(scope, 1);
        wrong["params"]["primaries"]["saturation"] = json!(-50.0);
        let e = r.err("adjust_node", wrong);
        assert!(e.message.contains("saturation"), "{}", e.message);
        assert_eq!(nodes(scope), 0);
        r.ok("adjust_node", grey(scope, 1));
        assert_eq!(nodes(scope), 1);
        let p = decode(&r.dir, &r.ok("view_frame", json!({"clip": clip}))).at(50, 50);
        assert!((p[0] - p[1]).abs() < 0.02, "{scope}: {p:?}");
        // One step back takes the node away again.
        r.ok("undo", json!({}));
        assert_eq!(nodes(scope), 0);
    }
}

#[test]
fn an_agent_can_load_view_adjust_and_export() {
    let r = Running::start("flow");
    let clip = r.ok("import_media", json!({"path": r.picture()}))["clip"].clone();
    let seen = decode(&r.dir, &r.ok("view_frame", json!({"clip": clip})));
    assert_eq!((seen.width, seen.height), (200, 100));
    assert_eq!(seen.at(150, 50)[0], 120.0 / 255.0);

    let node = r.ok(
        "adjust_node",
        json!({"clip": clip, "params": {"primaries": {"saturation": 0.0}}}),
    );
    assert_eq!(node["params"], json!({"primaries": {"saturation": 0.0}}));
    let p = decode(&r.dir, &r.ok("view_frame", json!({"clip": clip}))).at(50, 50);
    assert!(
        (p[0] - p[1]).abs() < 0.02 && (p[1] - p[2]).abs() < 0.02,
        "{p:?}"
    );

    let both = decode(
        &r.dir,
        &r.ok("view_frame", json!({"clip": clip, "compare": true})),
    );
    assert_eq!(both.width, 404);
    assert!(
        both.at(50, 50)[0] > both.at(50, 50)[1] + 0.3 && (both.at(254, 50)[0] - p[0]).abs() < 0.01
    );
    let zoom = decode(
        &r.dir,
        &r.ok(
            "view_frame",
            json!({"clip": clip, "region": [0.5, 0.0, 0.5, 1.0]}),
        ),
    );
    assert_eq!((zoom.width, zoom.height), (100, 100));

    // Isolate the red half, look at the key, and undo everything.
    r.ok("reset_node", json!({"clip": clip, "node": 1}));
    r.ok(
        "pick_qualifier",
        json!({"clip": clip, "points": [[0.2, 0.5]]}),
    );
    let matte = decode(
        &r.dir,
        &r.ok("view_frame", json!({"clip": clip, "view": "matte"})),
    );
    assert!(matte.at(50, 50)[0] > 0.95 && matte.at(150, 50)[0] < 0.05);
    let color = r.ok("sample_color", json!({"clip": clip, "x": 0.75, "y": 0.5}));
    assert!((color["display"][1].as_f64().unwrap() - 120.0 / 255.0).abs() < 0.002);
    let stats = r.ok("measure_frame", json!({"clip": clip}));
    assert!(stats["mean"][0].as_f64() > stats["mean"][2].as_f64());
    for kind in ["waveform", "parade", "vectorscope", "histogram", "cie"] {
        assert!(
            r.ok("view_scope", json!({"clip": clip, "scope_kind": kind}))["width"].as_u64()
                > Some(200)
        );
    }

    let from = json!({"clip": clip, "x": 0.75, "y": 0.5});
    let node = r.ok("pick_white_point", from.clone());
    assert!(node["params"]["primaries"]["gain"]["r"].as_f64().unwrap() > 1.0);
    r.err("pick_black_point", json!({"clip": clip, "x": 7, "y": 0.5}));
    r.ok("undo", json!({}));
    // A drawn picture has none.
    r.err("measure_noise", json!({"clip": clip}));
    let node = r.ok("pick_haze", from.clone());
    assert!(node["params"]["dehaze"]["color"][1].as_f64().unwrap() > 0.01);
    assert!((node["params"]["dehaze"]["amount"].as_f64().unwrap() - 0.8).abs() < 1e-6);
    r.ok("undo", json!({}));
    r.err("find_patch", json!({"clip": clip}));
    let light = r.ok("steady_light", json!({"clip": clip}));
    assert_eq!(
        (&light["complete"], &light["frames"]),
        (&json!(true), &json!(1))
    );
    r.ok("undo", json!({}));
    let node = r.ok("pick_even_out", from.clone());
    let even = &node["params"]["even_out"];
    assert!(even["color"][1].as_f64().unwrap() > 0.01);
    assert_eq!(
        (&even["hue"], &even["saturation"]),
        (&json!(0.5), &json!(0.5))
    );
    r.ok("undo", json!({}));
    let node = r.ok("key_screen", json!({"clip": clip, "cut_out": true}));
    assert_eq!(node["params"]["screen"]["enabled"], true);
    assert_eq!(r.ok("get_grade", json!({"clip": clip}))["alpha"], 1);
    r.err("key_screen", json!({"clip": clip, "points": [[7, 0.5]]}));
    r.ok("undo", json!({}));
    assert_eq!(r.ok("set_blanking", json!({"ratio": 4}))["blanking"], 4.0);
    let barred = decode(&r.dir, &r.ok("view_frame", json!({"clip": clip})));
    assert_eq!((barred.at(150, 10)[0], barred.at(150, 90)[0]), (0.0, 0.0));
    r.err("set_blanking", json!({"ratio": -2}));
    r.ok("set_blanking", json!({}));
    let done = r.ok("stabilize_clip", json!({"clip": clip}));
    assert_eq!(done["complete"], true, "a still needs no steadying");
    let found = r.ok("find_cuts", json!({"clip": clip}));
    assert_eq!(
        (&found["complete"], &found["cuts"]),
        (&json!(true), &json!([]))
    );
    r.err("split_clip", json!({"clip": clip, "at": [1]}));
    let info = r.ok(
        "update_clip",
        json!({"clip": clip, "stabilizer": {"mode": "lock", "strength": 0.5}}),
    );
    assert_eq!(info["stabilizer"]["mode"], "lock");
    r.err(
        "update_clip",
        json!({"clip": clip, "stabilizer": {"path": []}}),
    );

    r.ok("reset_node", json!({"clip": clip, "node": 1}));
    let lit = r.ok("printer_lights", json!({"clip": clip, "points": [2, 0, 0]}));
    assert!(lit["params"]["primaries"]["offset"]["r"].as_f64() > Some(0.0));
    let share = json!({"clip": clip, "node": 1, "shared": "day"});
    r.ok("update_node", share);
    let twin = r.ok("add_node", json!({"clip": clip, "shared": "day"}))["node"].clone();
    r.ok(
        "adjust_node",
        json!({"clip": clip, "node": twin, "params": {"primaries": {"contrast": 1.4}}}),
    );
    let grade = r.ok("get_grade", json!({"clip": clip}));
    for n in grade["nodes"].as_array().unwrap() {
        let contrast = n["params"]["primaries"]["contrast"].as_f64().unwrap();
        assert!((contrast - 1.4).abs() < 1e-6, "{grade}");
        assert_eq!(n["shared"], "day");
    }
    assert_eq!(
        r.ok("get_project", json!({}))["shared_nodes"],
        json!(["day"])
    );
    r.ok(
        "update_node",
        json!({"clip": clip, "node": twin, "shared": ""}),
    );
    r.ok("reset_node", json!({"clip": clip, "node": twin}));
    r.ok(
        "copy_node",
        json!({"from_clip": clip, "from_node": 1, "clip": clip, "node": twin}),
    );
    r.ok(
        "copy_grade",
        json!({"from": clip, "to": [clip], "append": true}),
    );
    let nodes = r.ok("get_project", json!({}))["clips"][0]["nodes"].clone();
    assert_eq!(nodes, 4);
    r.ok("undo", json!({}));
    r.ok("remove_node", json!({"clip": clip, "node": twin}));

    // A key can leave through the picture's alpha.
    let ends = |from: u32| json!({"clip": clip, "from": from, "to": 0, "key": true});
    r.ok("connect_nodes", ends(1));
    assert_eq!(r.ok("get_grade", json!({"clip": clip}))["alpha"], 1);
    r.ok("connect_nodes", ends(0));
    assert_eq!(
        r.ok("get_grade", json!({"clip": clip}))["alpha"],
        json!(null)
    );

    // Trims and lens settings are checked before anything changes.
    let info = r.ok(
        "update_clip",
        json!({"clip": clip, "range": [0, 0], "lens": {"distortion": 0.2}}),
    );
    assert_eq!(
        (&info["range"], &info["lens"]["vignette"]),
        (&json!([0, 0]), &json!(0.0))
    );
    for wrong in [
        json!({"clip": clip, "range": [0, 1]}),
        json!({"clip": clip, "range": [0]}),
        json!({"clip": clip, "lens": {"bend": 1}}),
    ] {
        r.err("update_clip", wrong);
    }
    r.ok(
        "update_clip",
        json!({"clip": clip, "range": [], "lens": {"distortion": 0}}),
    );

    // The output can be limited to a smaller gamut, by the name of one.
    let limit = |g: &str| json!({"output": "rec2100-pq", "gamut_limit": g});
    let color = r.ok("set_color_management", limit("p3-d65"));
    assert_eq!(color["output"]["gamut_limit"], "p3-d65");
    let seen = r.ok("measure_frame", json!({"clip": clip}));
    assert!(seen["outside"]["p3-d65"].as_f64().unwrap() < 0.01, "{seen}");
    r.err("set_color_management", limit("p4"));
    let color = r.ok("set_color_management", limit(""));
    assert_eq!(color["output"]["gamut_limit"], json!(null));
    r.ok("undo", json!({}));
    r.ok("undo", json!({}));

    // Dead pixels have to lie in the picture.
    for wrong in [
        json!([[100_000, 1, 1]]),
        json!([[1, 1, 9]]),
        json!([[1, 1]]),
    ] {
        r.err("update_clip", json!({"clip": clip, "dead_pixels": wrong}));
    }
    let info = r.ok(
        "update_clip",
        json!({"clip": clip, "dead_pixels": [[3, 4, 1]]}),
    );
    assert_eq!(info["dead_pixels"], json!([[3, 4, 1]]));
    let info = r.ok("update_clip", json!({"clip": clip, "dead_pixels": []}));
    assert_eq!(info["dead_pixels"], json!(null));
    r.err("find_dead_pixels", json!({"clip": clip}));

    // Flags and notes are for finding things again.
    let marks = json!({"clip": clip, "flags": ["red", "blue", "red"],
        "markers": [{"frame": 0, "color": "green", "note": "start"}]});
    let info = r.ok("update_clip", marks);
    assert_eq!(info["flags"], json!(["blue", "red"]));
    assert_eq!(info["markers"][0]["note"], "start");
    for wrong in [
        json!({"clip": clip, "flags": ["mauve"]}),
        json!({"clip": clip, "markers": [{"frame": 1}]}),
        json!({"clip": clip, "markers": [{"note": "where?"}]}),
    ] {
        r.err("update_clip", wrong);
    }
    let info = r.ok(
        "update_clip",
        json!({"clip": clip, "flags": [], "markers": []}),
    );
    assert_eq!(
        (&info["flags"], &info["markers"]),
        (&json!(null), &json!(null))
    );
    r.err("mark_dead_pixel", json!({"clip": clip, "x": 2, "y": 0}));

    // A second eye, here the same file.
    let right = r.dir.join("in.png");
    r.err("set_stereo", json!({"clip": clip, "convergence": 0.01}));
    let info = r.ok(
        "set_stereo",
        json!({"clip": clip, "right": right, "convergence": 0.01}),
    );
    assert_eq!(info["stereo"]["zoom"], 1.0);
    r.ok("view_frame", json!({"clip": clip, "eyes": "anaglyph"}));
    r.err("view_frame", json!({"clip": clip, "eyes": "third"}));
    let info = r.ok("set_stereo", json!({"clip": clip, "right": ""}));
    assert_eq!(info["stereo"], json!(null));

    // The same picture through an edit list, graded from a saved project.
    let old = r.dir.join("old.crispen");
    r.ok("save_project", json!({"path": old}));
    let list = r.dir.join("cut.edl");
    let event = "001 AX V C 00:00:00:00 00:00:00:01 01:00:00:00 01:00:00:01\n\
        * FROM CLIP NAME: in.png\n\
        002 AX V C 00:00:00:00 00:00:00:01 01:00:00:01 01:00:00:02\n\
        * FROM CLIP NAME: lost.png\n";
    std::fs::write(&list, event).unwrap();
    let cut = r.ok("import_edit", json!({"path": list, "folders": [r.dir]}));
    assert_eq!(cut["clips"][0]["range"], json!([0, 0]));
    assert_eq!(cut["missing"].as_array().unwrap().len(), 1);
    let new = &cut["clips"][0]["clip"];
    let traced = r.ok("color_trace", json!({"path": old, "clips": [new]}));
    assert_eq!(&traced["matched"][0]["clip"], new, "{traced}");
    let placed = json!({"clip": new, "placement": {"speed": 0.25, "gap": 2, "fade_out": 2, "between": "motion"}});
    assert_eq!(r.ok("update_clip", placed)["placement"]["dissolve"], 0);
    r.err(
        "update_clip",
        json!({"clip": new, "placement": {"between": "magic"}}),
    );
    r.err(
        "update_clip",
        json!({"clip": new, "placement": {"speed": 0}}),
    );
    r.err("set_frame_rate", json!({"fps": 0}));
    r.ok("set_frame_rate", json!({"fps": 25}));
    let joined = json!({"clip": new, "followed_by": [clip], "path": r.dir.join("all.####.png"), "format": "png8"});
    assert_eq!(r.ok("start_export", joined)["total"], 2 + 4 + 1);
    let edit = |frame: u32| json!({"clips": [new, clip], "frame": frame, "max_size": 64});
    let gap = r.ok("view_edit", edit(0));
    assert_eq!((&gap["length"], &gap["fps"]), (&json!(7), &json!(25.0)));
    assert_eq!(
        (&gap["clip"], decode(&r.dir, &gap).at(20, 20)[0]),
        (&json!(null), 0.0)
    );
    assert_eq!(&r.ok("view_edit", edit(5))["clip"], new);
    assert_eq!(r.ok("view_edit", edit(6))["clip"], json!(clip));
    r.err("view_edit", edit(7));
    let with = |burn_in: serde_json::Value| json!({"clip": clip, "path": r.dir.join("burn.####.png"), "format": "png8", "burn_in": burn_in});
    for wrong in [
        json!({"texts": [{"text": "{name}"}]}),
        json!({"texts": [{"text": "a", "place": "above"}]}),
        json!({"texts": [{"text": "a", "size": 3}]}),
        json!({"picture": {"path": "/nowhere.png"}}),
    ] {
        r.err("start_export", with(wrong));
    }
    let good = json!({"texts": [{"text": "{clip} {film}", "place": "top-left"}]});
    r.ok("start_export", with(good));
    r.ok("remove_clip", json!({"clip": new}));

    let out = r.dir.join("out.tif");
    r.ok("export_frame", json!({"clip": clip, "path": out}));
    assert_eq!(load(&out).unwrap().pixels.bits(), 16);
    assert!(
        r.err("export_frame", json!({"clip": clip, "path": out}))
            .message
            .contains("exists")
    );
    assert_eq!(
        r.err(
            "export_frame",
            json!({"clip": clip, "path": r.dir.join("in.png"), "overwrite": true})
        )
        .code,
        RpcError::INVALID_PARAMS
    );

    let file = r.dir.join("p.crispen");
    r.ok("save_project", json!({"path": file}));
    r.ok("new_project", json!({}));
    let p = r.ok("open_project", json!({"path": file}));
    assert_eq!(p["clips"].as_array().unwrap().len(), 1);
}

#[test]
fn mistakes_are_named_and_change_nothing() {
    let r = Running::start("errors");
    let clip = r.ok("import_media", json!({"path": r.picture()}))["clip"].clone();
    let grade = r.ok("get_grade", json!({"clip": clip}));
    let e = r.err(
        "adjust_node",
        json!({"clip": clip, "params": {"hdr": {"contrast": -5}}}),
    );
    assert!(
        e.message.contains("`hdr.contrast` goes from 0 to 2"),
        "{e:?}"
    );
    r.err(
        "set_keyframe",
        json!({"clip": clip, "node": 1, "path": "primaries.contrast", "frame": 0, "value": 9.0}),
    );
    assert_eq!(r.ok("get_grade", json!({"clip": clip})), grade);
    let hdr = &r.ok("describe_tools", json!({"tool": "hdr"}))["tools"][0];
    assert_eq!(hdr["limits"]["contrast"], json!([0.0, 2.0]));
    let before = r.ok("get_status", json!({}))["revision"].clone();
    let e = r.err(
        "adjust_node",
        json!({"clip": clip, "params": {"primaries": {"contarst": 1.2}}}),
    );
    assert_eq!(e.code, RpcError::INVALID_PARAMS);
    assert!(e.message.contains("contarst"), "{}", e.message);
    let e = r.err("view_frame", json!({"clip": clip, "widht": 10}));
    assert!(e.message.contains("widht"));
    assert_eq!(
        r.err("view_frame", json!({"clip": 77})).code,
        RpcError::INVALID_PARAMS
    );
    assert_eq!(r.err("paint", json!({})).code, RpcError::UNKNOWN_METHOD);
    assert_eq!(
        r.err("import_media", json!({"path": "/nowhere.png"})).code,
        RpcError::FAILED
    );
    assert_eq!(r.err("new_project", json!({})).code, RpcError::FAILED);
    assert_eq!(r.ok("get_status", json!({}))["revision"], before);
}

#[test]
fn web_pages_cannot_reach_the_server() {
    let r = Running::start("web");
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"get_status"}"#;
    let post = |host: &str, extra: &str, kind: &str| {
        r.raw(&format!(
            "POST /rpc HTTP/1.1\r\nHost: {host}\r\n{extra}Content-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ))
    };
    let here = format!("127.0.0.1:{}", r.port);
    assert!(post(&here, "", "application/json").starts_with("HTTP/1.1 200"));
    assert!(post("evil.example", "", "application/json").starts_with("HTTP/1.1 403"));
    assert!(
        post(
            &here,
            "Origin: https://evil.example\r\n",
            "application/json"
        )
        .starts_with("HTTP/1.1 403")
    );
    assert!(
        post(
            &here,
            "Origin: http://localhost.evil.example\r\n",
            "application/json"
        )
        .starts_with("HTTP/1.1 403")
    );
    assert!(post(&here, "", "text/plain").starts_with("HTTP/1.1 415"));
    let huge = r.raw(&format!(
        "POST /rpc HTTP/1.1\r\nHost: {here}\r\nContent-Type: application/json\r\nContent-Length: 99999999\r\nConnection: close\r\n\r\n"
    ));
    assert!(huge.starts_with("HTTP/1.1 413"), "{huge}");
    assert!(
        r.raw(&format!(
            "GET /health HTTP/1.1\r\nHost: {here}\r\nConnection: close\r\n\r\n"
        ))
        .contains("ok")
    );
}

#[test]
fn mcp_clients_can_list_and_call_tools() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_crispen-rpc"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut ask = |m: Value| -> Value {
        writeln!(input, "{m}").unwrap();
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };
    let hello = ask(
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}),
    );
    assert_eq!(hello["result"]["protocolVersion"], "2025-03-26");
    let tools = ask(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let tools = tools["result"]["tools"].as_array().unwrap().clone();
    assert!(tools.len() > 40);
    for t in &tools {
        assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
        assert!(!t["description"].as_str().unwrap().is_empty());
        assert!(
            !t["inputSchema"].to_string().contains("$ref"),
            "{}",
            t["name"]
        );
    }

    let r = Running::start("mcp");
    let mut tool = |name: &str, a: Value| {
        ask(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": name, "arguments": a}}))["result"].clone()
    };
    assert!(
        tool("import_media", json!({"path": r.picture()}))["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("\"clip\":1")
    );
    let seen = tool("view_frame", json!({"clip": 1}));
    assert_eq!(
        (
            seen["content"][0]["type"].as_str(),
            seen["content"][0]["mimeType"].as_str()
        ),
        (Some("image"), Some("image/png"))
    );
    assert_eq!(tool("view_frame", json!({"clip": 9}))["isError"], true);
    drop(input);
    assert!(child.wait().unwrap().success());
}

#[test]
#[cfg(all(feature = "ofx", target_os = "linux"))]
fn agents_can_use_openfx_plug_ins() {
    let r = Running::start("plugins");
    let built = Command::new("cc")
        .args(["-shared", "-fPIC", "-w", "-O1"])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../crispen-ofx/tests/plugin.c"
        ))
        .arg("-o")
        .arg(r.dir.join("test.ofx"))
        .status()
        .unwrap();
    assert!(built.success());
    let id = "org.crispen.test.gain";
    let list = r.ok("list_plugins", json!({}));
    let ours = |p: &&Value| p["id"] == id;
    assert!(list["plugins"].as_array().unwrap().iter().any(|p| ours(&p)));
    let about = r.ok("describe_plugin", json!({"plugin": id}));
    assert_eq!(about["params"][0]["name"], "gain");
    assert_eq!(about["params"][0]["range"], json!([0.0, 4.0]));

    let clip = r.ok("import_media", json!({"path": r.picture()}))["clip"].clone();
    let view = |r: &Running| decode(&r.dir, &r.ok("view_frame", json!({"clip": clip}))).at(150, 50);
    let before = view(&r);
    let revision = r.ok("get_status", json!({}))["revision"].clone();
    let e = r.err(
        "add_effect",
        json!({"clip": clip, "plugin": id, "params": {"gian": 1}}),
    );
    assert!(e.message.contains("gian"), "{}", e.message);
    assert_eq!(r.ok("get_status", json!({}))["revision"], revision);
    let fx = r.ok(
        "add_effect",
        json!({"clip": clip, "plugin": id, "params": {"tint": [0.2, 0, 0]}}),
    );
    assert_eq!(fx["label"], "Test gain");
    let after = view(&r);
    assert!(after[0] > before[0] + 0.1, "{before:?} {after:?}");
    let node = fx["node"].clone();
    r.ok(
        "adjust_node",
        json!({"clip": clip, "node": node, "params": {"tint": null}}),
    );
    assert_eq!(view(&r), before);
    r.ok(
        "adjust_node",
        json!({"clip": clip, "node": node, "params": {"gain": 0.5}}),
    );
    // A setting moves between its keyframes, and an edit at a frame keys it.
    let key = |path: &str, value: f32| json!({"clip": clip, "node": node, "path": path, "frame": 0, "value": value});
    r.ok("set_keyframe", key("gain", 0.0));
    assert!(view(&r)[0] < 0.01);
    r.ok(
        "adjust_node",
        json!({"clip": clip, "node": node, "params": {"gain": 1}, "frame": 0}),
    );
    assert_eq!(view(&r), before);
    r.ok("set_keyframe", key("tint.0", 0.2));
    assert!(view(&r)[0] > before[0]);
    assert!(
        r.err("set_keyframe", key("note", 1.0))
            .message
            .contains("not a number")
    );
    r.err("set_keyframe", key("tint.7", 1.0));
    let tracks = r.ok("get_grade", json!({"clip": clip}))["animation"].clone();
    assert_eq!(tracks.as_array().unwrap().len(), 2, "{tracks}");
    assert_eq!(
        r.ok("reset_node", json!({"clip": clip, "node": node}))["effect"]["params"],
        json!({})
    );
}

#[cfg(feature = "objects")]
#[test]
fn objects_need_the_model_and_are_then_selected() {
    let select = json!({"clip": 1, "points": [[0.25, 0.5]]});
    let r = Running::start("no-model");
    r.ok("import_media", json!({"path": r.picture()}));
    let e = r.err("select_object", select.clone());
    // Which of its files depends on whether there is a graphics card.
    assert!(e.message.contains("sam2.1_small"), "{e:?}");
    let none = r.ok("get_object", json!({"clip": 1, "node": 1}));
    assert_eq!(
        (&none["object"]["mask"], &none["frames"]),
        (&json!(""), &json!([]))
    );

    let e = r.err("select_face", json!({"clip": 1, "part": "skin"}));
    assert!(e.message.contains("yunet"), "{e:?}");
    r.err("select_face", json!({"clip": 1, "part": "knees"}));
    let e = r.err("retouch_face", json!({"clip": 1}));
    assert!(e.message.contains("yunet"), "{e:?}");
    let e = r.err("find_depth", json!({"clip": 1}));
    assert!(e.message.contains("depth_anything_v2_small.onnx"), "{e:?}");
    assert_eq!(r.ok("get_depth", json!({"clip": 1}))["frames"], json!([]));

    let Some(models) = std::env::var_os("CRISPEN_MODELS") else {
        eprintln!("skipped: CRISPEN_MODELS is not set");
        return;
    };
    let r = Running::with_models("model", Some(models));
    r.ok("import_media", json!({"path": r.picture()}));
    let found = r.ok("select_object", select);
    assert_eq!(found["state"], "done");
    let object = r.ok("get_object", json!({"clip": 1, "node": 1}));
    assert_eq!(object["frames"], json!([[0, 0]]));
    let seen = r.ok("view_frame", json!({"clip": 1, "view": "matte"}));
    let seen = decode(&r.dir, &seen);
    assert!(seen.at(50, 50)[0] > 0.95 && seen.at(150, 50)[0] < 0.05);

    let found = r.ok("find_depth", json!({"clip": 1}));
    assert_eq!(
        (&found["state"], &found["search"]),
        (&json!("done"), &json!("depth"))
    );
    assert_eq!(
        r.ok("get_depth", json!({"clip": 1}))["frames"],
        json!([[0, 0]])
    );
    let lit = json!({"clip": 1, "params": {
        "object": {"enabled": false}, "depth": {"enabled": true}, "relight": {"enabled": true}
    }});
    r.ok("adjust_node", lit);
    r.ok("stop_depth", json!({"clip": 1, "forget": true}));
    assert_eq!(r.ok("get_depth", json!({"clip": 1}))["frames"], json!([]));
}

/// Two plain unlit squares beside each other.
fn write_scene(dir: &std::path::Path) -> PathBuf {
    let corners = [[-0.9f32, -0.9], [0.9, -0.9], [0.9, 0.9], [-0.9, 0.9]];
    let corners = corners.iter().flat_map(|[x, y]| [*x, *y, 0.0]);
    let mut bytes: Vec<u8> = corners.flat_map(f32::to_le_bytes).collect();
    bytes.extend([0u16, 1, 2, 0, 2, 3].into_iter().flat_map(u16::to_le_bytes));
    std::fs::write(dir.join("mesh.bin"), &bytes).unwrap();
    let paint = |rgb: [f32; 3]| {
        json!({"extensions": {"KHR_materials_unlit": {}},
               "pbrMetallicRoughness": {"baseColorFactor": [rgb[0], rgb[1], rgb[2], 1.0]}})
    };
    let mesh = |m: u32| json!({"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": m}]});
    let file = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2]}],
        "nodes": [
            {"name": "one", "mesh": 0, "translation": [-1.0, 0.0, 0.0]},
            {"name": "two", "mesh": 1, "translation": [1.0, 0.0, 0.0]},
            {"name": "view", "camera": 0, "translation": [0.0, 0.0, 5.0]},
        ],
        "cameras": [{"type": "orthographic", "orthographic": {
            "xmag": 2.0, "ymag": 1.0, "znear": 0.1, "zfar": 10.0}}],
        "meshes": [mesh(0), mesh(1)],
        "materials": [paint([0.4, 0.1, 0.1]), paint([0.2, 0.2, 0.2])],
        "buffers": [{"uri": "mesh.bin", "byteLength": bytes.len()}],
        "bufferViews": [{"buffer": 0, "byteLength": bytes.len()}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [-0.9, -0.9, 0.0], "max": [0.9, 0.9, 0.0]},
            {"bufferView": 0, "byteOffset": 48, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
    });
    let path = dir.join("two.gltf");
    std::fs::write(&path, file.to_string()).unwrap();
    path
}

#[test]
fn an_agent_can_grade_a_scene_and_its_objects() {
    let r = Running::start("scene");
    let path = write_scene(&r.dir);
    let clip = match call(r.port, "import_media", &json!({"path": path})) {
        Ok(v) => v["clip"].clone(),
        Err(e) if std::env::var_os("CRISPEN_REQUIRE_GPU").is_none() => {
            assert!(e.message.contains("GPU"), "{e:?}");
            return;
        }
        Err(e) => panic!("{e:?}"),
    };
    let set = json!({"clip": clip, "size": [200, 100], "background": [0.0, 0.0, 0.0]});
    let scene = r.ok("set_scene", set);
    assert_eq!(scene["settings"]["size"], json!([200, 100]));
    assert_eq!(scene["objects"][1]["name"], "two");
    let view = || decode(&r.dir, &r.ok("view_frame", json!({"clip": clip})));
    let plain = view();
    let found = r.ok("pick_object", json!({"clip": clip, "x": 0.25, "y": 0.5}));
    let one = found["object"]["id"].clone();
    assert_eq!(found["object"]["name"], "one");
    let nothing = r.ok("pick_object", json!({"clip": clip, "x": 0.5, "y": 0.01}));
    assert_eq!(nothing["object"], Value::Null);

    // One object in the finished picture.
    let node = r.ok("grade_object", json!({"clip": clip, "object": one}));
    let brighter = json!({"hdr": {"global": {"exposure": 1.0}}});
    r.ok(
        "adjust_node",
        json!({"clip": clip, "node": node["node"], "params": brighter}),
    );
    let picture = view();
    assert!(picture.at(50, 50)[0] > plain.at(50, 50)[0] + 0.1);
    assert_eq!(picture.at(150, 50), plain.at(150, 50));

    // The other one in its textures.
    let scope = json!({"textures": scene["objects"][1]["id"]});
    r.ok(
        "adjust_node",
        json!({"clip": clip, "scope": scope, "params": brighter}),
    );
    let both = view();
    assert_eq!(both.at(50, 50), picture.at(50, 50));
    assert!(both.at(150, 50)[0] > plain.at(150, 50)[0] + 0.1);
    let after = r.ok("get_scene", json!({"clip": clip}));
    assert_eq!(after["objects"][1]["textures_graded"], true);
    let files = r.ok(
        "export_textures",
        json!({"clip": clip, "object": scope["textures"], "folder": r.dir}),
    );
    assert_eq!(files["files"].as_array().unwrap().len(), 1);

    let near = json!({"clip": clip, "look_at": {"object": one}, "orbit": {"yaw": 0, "pitch": 0}});
    let near = r.ok("set_scene", near);
    let x = near["settings"]["camera"]["orbit"]["target"][0]
        .as_f64()
        .unwrap();
    assert!((x + 1.0).abs() < 1e-3, "{near}");
    for wrong in [
        json!({"clip": clip, "camera": 4}),
        json!({"clip": clip, "camera": 0, "look_at": "all"}),
        json!({"clip": clip, "look_at": {"object": 77}}),
        json!({"clip": clip, "size": [1, 1]}),
    ] {
        r.err("set_scene", wrong);
    }
}

#[test]
fn agents_can_write_scripts() {
    let r = Running::start("scripts");
    let clip = r.ok("import_media", json!({"path": r.picture()}))["clip"].clone();
    let head = "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B)";
    let text = format!(
        "DEFINE_UI_PARAMS(amount, Amount, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 1.0, 0.1)
{head}
{{
    float y = p_R * 0.2f + p_G * 0.7f + p_B * 0.1f;
    return make_float3(y, y, y) * amount + make_float3(p_R, p_G, p_B) * (1.0f - amount);
}}"
    );
    let e = r.err(
        "import_script",
        json!({"name": "grey", "text": format!("{text} x")}),
    );
    assert!(
        e.message.starts_with("grey.dctl, line 6: "),
        "{}",
        e.message
    );
    r.err("import_script", json!({"name": "grey"}));
    let made = r.ok("import_script", json!({"name": "grey", "text": text}));
    assert_eq!(made["params"][0]["range"], json!([0.0, 1.0]));
    let id = made["plugin"].clone();
    let about = r.ok("describe_plugin", json!({"plugin": id}));
    assert_eq!(about["key"], "ignored");
    assert_eq!(r.ok("get_project", json!({}))["scripts"], json!(["grey"]));
    let files = r.ok("get_script", json!({"name": "grey"}))["files"].clone();
    assert_eq!(files["grey.dctl"], text);

    let view = |r: &Running| decode(&r.dir, &r.ok("view_frame", json!({"clip": clip}))).at(50, 50);
    let before = view(&r);
    let fx = r.ok("add_effect", json!({"clip": clip, "plugin": id}));
    let grey = view(&r);
    assert!((grey[0] - grey[2]).abs() < 0.01, "{grey:?}");
    let off = json!({"clip": clip, "node": fx["node"], "params": {"amount": 0}});
    r.ok("adjust_node", off);
    let same = view(&r);
    assert!(
        (0..3).all(|c| (same[c] - before[c]).abs() < 0.01),
        "{same:?}"
    );
    r.err("remove_script", json!({"name": "grey"}));
}
