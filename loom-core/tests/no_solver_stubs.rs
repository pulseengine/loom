//! Code compiled only without the `verification` feature may not accept a
//! change. `loom.wasm` is built that way, and up to 1.8.0 its validator
//! answered "fine" to everything. This test reads the source, so it runs in
//! the ordinary build as well.

const GATE: &str = "#[cfg(not(feature = \"verification\"))]";
const ACCEPTS: &[&str] = &[
    "Ok(true)",
    "Ok(())",
    "Verified",
    "Equivalent",
    "Proven",
    "true",
];

/// The item after each gate, up to the first line that closes it.
fn gated_items(source: &str) -> Vec<String> {
    let lines: Vec<&str> = source.lines().collect();
    let mut items = Vec::new();
    for (at, line) in lines.iter().enumerate() {
        if line.trim() != GATE {
            continue;
        }
        let indent = &line[..line.len() - line.trim_start().len()];
        let mut item = String::new();
        for line in &lines[at + 1..] {
            item += line;
            item.push('\n');
            let closes = line.trim_end().ends_with(['}', ';']);
            if closes && line.starts_with(indent) && !line[indent.len()..].starts_with(' ') {
                break;
            }
        }
        items.push(item);
    }
    items
}

/// Functions in `item` that can accept without comparing the two bodies.
fn accepting(item: &str) -> Vec<String> {
    let code: String = item
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| format!("{l}\n"))
        .collect();
    code.split("fn ")
        .skip(1)
        .filter(|f| !f.contains("same_function(") && !f.contains("self.verify"))
        .filter(|f| {
            f.split_once('{').is_some_and(|(_, body)| {
                ACCEPTS.iter().any(|a| {
                    body.split(|c: char| c.is_whitespace() || c == ';' || c == ',')
                        .any(|word| word == *a || word.ends_with(&format!("::{a}")))
                })
            })
        })
        .map(|f| f.lines().next().unwrap_or_default().to_string())
        .collect()
}

#[test]
fn no_stub_accepts_a_change() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let (mut items, mut bad) = (0, Vec::new());
    for entry in std::fs::read_dir(src).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "rs") {
            for item in gated_items(&std::fs::read_to_string(&path).unwrap()) {
                items += 1;
                bad.extend(accepting(&item));
            }
        }
    }
    assert!(items >= 10, "found only {items} gated items");
    assert!(bad.is_empty(), "accept without a solver: {bad:#?}");
}

#[test]
fn the_check_sees_the_1_8_0_stubs() {
    for body in [
        "pub fn verify(&self, _o: &F) -> Result<()> {\n        Ok(())\n    }",
        "pub fn verify_or_revert(&self, _f: &mut F) -> bool {\n        true\n    }",
        "pub fn with_result(_o: &F) -> VerificationResult {\n    VerificationResult::Verified\n}",
        "pub fn module(_o: &M) -> Result<bool> {\n    Ok(true)\n}",
    ] {
        assert_eq!(accepting(body).len(), 1, "{body}");
    }
}
