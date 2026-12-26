//! LOOM Command-Line Interface
//!
//! Command-line tool for optimizing WebAssembly modules

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::Path;
use std::time::Instant;

mod proven_safe;

#[derive(Parser)]
#[command(name = "loom")]
#[command(author = "PulseEngine")]
#[command(version = env!("CARGO_PKG_VERSION"))]
#[command(about = "LOOM - Formally Verified WebAssembly Optimizer", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Optimize a WebAssembly module
    Optimize {
        /// Input WebAssembly file (.wasm or .wat)
        #[arg(value_name = "INPUT")]
        input: String,

        /// Output file path
        #[arg(short, long, value_name = "OUTPUT")]
        output: Option<String>,

        /// Output WAT text format instead of binary
        #[arg(long)]
        wat: bool,

        /// Show optimization statistics
        #[arg(long)]
        stats: bool,

        /// Write the validation outcome of every attempt (one function after
        /// one pass) as JSON to FILE: counts by outcome, deciding engine and
        /// reason, the solver budgets in effect, and one record per attempt.
        #[arg(long, value_name = "FILE")]
        stats_json: Option<String>,

        /// Read the written module back and compare it with the input. A
        /// function is proven when both versions give the same results
        /// whenever both finish; that the new version finishes is not shown.
        #[arg(long)]
        verify: bool,

        /// Accepted for compatibility and has no effect: loom writes no
        /// transformation attestation section yet (#576)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        #[cfg(feature = "attestation")]
        attestation: bool,

        /// Select specific optimization passes (comma-separated)
        /// Available: directize,inline,forward-carrier,narrow-div,dce-functions,precompute,constant-folding,canonicalize,egraph,peephole-synth,cse,advanced,branches,dce,merge-blocks,vacuum,simplify-locals,dead-stores,dead-locals,vacuum-final
        /// Example: --passes inline,constant-folding,dce
        /// Default: all passes
        #[arg(long, value_delimiter = ',')]
        passes: Option<Vec<String>>,

        /// Number of optimization islands to run in parallel (issue #71).
        /// 1 = current serial pipeline (default). N>1 runs the first N
        /// entries of `loom_core::islands::DEFAULT_ISLANDS` concurrently
        /// via rayon, then picks the smallest verified result.
        /// Maximum is 4 (the size of the default fleet).
        #[arg(long, default_value_t = 1)]
        islands: usize,

        /// Behavioral differential gate (#238): after optimizing, execute the
        /// original and optimized modules through wasmtime and compare outputs.
        /// HARD FAIL — on any output divergence OR if execution was inconclusive
        /// (could not instantiate / no runnable exports), the optimization is
        /// REJECTED: the original is written to the output path and the process
        /// exits non-zero. Refuses to certify behavior it never observed.
        #[arg(long)]
        #[cfg(feature = "differential")]
        differential: bool,

        /// (#239) For COMPONENTS: also strip the `component-type` metadata custom
        /// section. Default is to PRESERVE it — `wit-component` introspection
        /// (e.g. `wasm-tools component wit`) depends on it. Stripping is sound
        /// (the section is inert to execution) but degrades tooling.
        #[arg(long)]
        strip_component_type: bool,

        /// (#239 Phase B) For COMPONENTS: disable the component-level
        /// reachability GC. By default loom drops nested-core-module functions
        /// that the component provably never references (e.g. an unreachable
        /// `cabi_realloc` on an all-scalar interface, #303). The pass is
        /// removal-only and already reverts itself if the result does not
        /// validate; this switch exists so an integrator can bisect against it.
        #[arg(long)]
        no_reachability_gc: bool,

        /// (#231) Emit a `wsc.facts` custom section (schema v1) carrying the
        /// proof-carrying value-range facts loom established, keyed to the
        /// FINAL operator sequence. Default OFF — facts-absent output is
        /// byte-identical to prior releases. Facts are optional accelerators
        /// for a downstream verified compiler (synth); they never change wasm
        /// execution semantics.
        #[arg(long)]
        facts: bool,

        /// (#555) Keep the optimized output even when it is larger than the
        /// input. By default a module or component that optimization made
        /// larger is not written: the input is written unchanged instead, and
        /// stdout and --stats-json say so.
        #[arg(long)]
        allow_growth: bool,

        /// (#581) Write the memory accesses of the output module that use a
        /// literal address and lie within the declared minimum memory, as
        /// JSON in the `scry/safe-accesses/v1` schema synth reads with
        /// `--proven-safe`. Core modules with binary output only.
        #[arg(long, value_name = "FILE")]
        proven_safe: Option<String>,
    },

    /// Verify ISLE optimization rules (NOT YET IMPLEMENTED — always exits 2)
    Verify {
        /// ISLE file to verify
        #[arg(value_name = "ISLE_FILE")]
        isle_file: String,
    },

    /// Show version information
    Version,
}

/// Statistics for a single pass
#[derive(Debug, Clone)]
struct PassStats {
    name: String,
    instructions_before: usize,
    instructions_after: usize,
    #[allow(dead_code)]
    reduction: i64, // Can be negative if pass adds instructions
}

/// Statistics about the optimization
#[derive(Debug, Default)]
struct OptimizationStats {
    instructions_before: usize,
    instructions_after: usize,
    bytes_before: usize,
    bytes_after: usize,
    optimization_time_ms: u128,
    constant_folds: usize,
    pass_stats: Vec<PassStats>,
    reencoding_bytes: Option<usize>, // Bytes after re-encoding with no optimization
}

impl OptimizationStats {
    fn print(&self) {
        println!("\n📊 Optimization Statistics");
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        println!(
            "Instructions: {} → {} ({})",
            self.instructions_before,
            self.instructions_after,
            describe_change(self.instructions_before, self.instructions_after)
        );
        println!(
            "Binary size:  {} → {} bytes ({})",
            self.bytes_before,
            self.bytes_after,
            describe_change(self.bytes_before, self.bytes_after)
        );

        // Show re-encoding baseline if available
        if let Some(reenc) = self.reencoding_bytes {
            let reenc_effect = self.bytes_before as i64 - reenc as i64;
            let opt_effect = reenc as i64 - self.bytes_after as i64;
            println!();
            println!(
                "  Re-encoding effect: {} bytes ({:+})",
                reenc, -reenc_effect
            );
            if opt_effect > 0 {
                println!("  Optimization effect: {} bytes reduction", opt_effect);
            } else if opt_effect == 0 {
                println!("  Optimization effect: no change");
            } else {
                println!("  Optimization effect: +{} bytes growth", -opt_effect);
            }
        }

        println!("Constant folds: {}", self.constant_folds);
        println!("Optimization time: {} ms", self.optimization_time_ms);

        // Per-pass breakdown
        if !self.pass_stats.is_empty() {
            println!();
            println!("📈 Per-Pass Breakdown");
            println!("─────────────────────────────────────────");
            for pass in &self.pass_stats {
                // after - before: growth is +N, a reduction -N, as on the re-encoding line (#554)
                let delta = pass.instructions_after as i64 - pass.instructions_before as i64;
                if delta != 0 {
                    println!(
                        "  {:20} {:4} → {:4} ({:+} instructions)",
                        pass.name, pass.instructions_before, pass.instructions_after, delta
                    );
                }
            }

            // Show passes that did nothing
            let inactive: Vec<_> = self
                .pass_stats
                .iter()
                .filter(|p| p.instructions_before == p.instructions_after)
                .map(|p| p.name.as_str())
                .collect();
            if !inactive.is_empty() {
                println!("  (no effect: {})", inactive.join(", "));
            }
        }

        // Verification coverage (#331). The revert summary below answers
        // "how often did verification catch something?"; it has no
        // denominator, so on its own it cannot answer "how much was verified
        // at all?" — and the outcome that matters most is invisible to it by
        // construction: a transform KEPT without a proof does not revert, so
        // it never appears in a revert count.
        //
        // loom keeps such transforms deliberately and for stated reasons.
        // That is defensible; reporting success without mentioning it is not
        // (REQ-3). So the denominator is printed whether or not anything was
        // skipped, and an incomplete run says so in as many words.
        let coverage = loom_core::stats::coverage_summary();
        if coverage.attempts() > 0 {
            println!();
            println!("🔍 Verification Coverage");
            println!("─────────────────────────────────────────");
            match coverage.proven_percentage() {
                Some(pct) => println!(
                    "  Proven:  {}/{} attempts ({:.1}%)",
                    coverage.proven,
                    coverage.attempts(),
                    pct
                ),
                None => println!("  Proven:  0/0 attempts"),
            }
            // What "proven" rests on, by deciding engine. `unchanged` is a
            // pass that left the function as it was; only `ordeal` carries a
            // re-checked certificate.
            let by_engine = loom_core::stats::attempt_accounting().proven_by_engine();
            if !by_engine.is_empty() {
                let parts: Vec<String> = by_engine
                    .iter()
                    .map(|(e, n)| format!("{} {}", e.label(), n))
                    .collect();
                println!("    by engine: {}", parts.join(", "));
            }
            if !coverage.kept_unproven.is_empty() {
                println!(
                    "  Kept WITHOUT proof: {} attempt(s)",
                    coverage.total_kept_unproven()
                );
                for (reason, count) in &coverage.kept_unproven {
                    println!("    {:36} {}", reason, count);
                }
            }
            if coverage.reverted > 0 {
                println!("  Rejected (reverted): {}", coverage.reverted);
            }
            println!("  (one attempt = one function, one pass — not one function)");
            if !coverage.is_fully_proven() {
                println!();
                println!("  ⚠️  Not every transform in this output carries a proof.");
            }
        }

        // Per-pass revert summary — counts how many functions each pass
        // tried to transform and then reverted because the verifier
        // rejected the result. Non-zero counts indicate verification
        // saved a potential miscompile.
        let reverts = loom_core::stats::revert_summary();
        if !reverts.is_empty() {
            println!();
            println!("🔁 Verification Reverts");
            println!("─────────────────────────────────────────");
            for (pass, count) in &reverts {
                println!("  {:30} {} function(s) reverted", pass, count);
            }
            let total: u64 = reverts.values().sum();
            println!("  Total: {} revert(s)", total);
        }

        // Reverts a pass decided by its own check, with no validator verdict.
        let pass_reverts = loom_core::stats::pass_revert_summary();
        if !pass_reverts.is_empty() {
            println!();
            println!("↩️  Reverted by a pass check (not a validator verdict)");
            println!("─────────────────────────────────────────");
            for (key, count) in &pass_reverts {
                println!("  {:30} {}", key, count);
            }
        }
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    }
}

/// The change from `before` to `after` as a percentage of `before`, with a
/// word that matches its sign: "12.3% reduction", "+17.9% growth" or
/// "no change". The word comes from the sign of the raw difference, so a
/// change too small to show at one decimal still names its direction (#554).
fn describe_change(before: usize, after: usize) -> String {
    if after == before {
        return "no change".to_string();
    }
    if before == 0 {
        // after != before, so after > 0
        return "growth from 0".to_string();
    }
    let pct = before.abs_diff(after) as f64 / before as f64 * 100.0;
    if after < before {
        format!("{:.1}% reduction", pct)
    } else {
        format!("+{:.1}% growth", pct)
    }
}

/// Count instructions in a module
fn count_instructions(module: &loom_core::Module) -> usize {
    module.functions.iter().map(|f| f.instructions.len()).sum()
}

/// Count constant folding opportunities (I32Add with two constants)
fn count_constant_folds(module: &loom_core::Module) -> usize {
    use loom_core::Instruction;

    let mut count = 0;
    for func in &module.functions {
        let instrs = &func.instructions;
        for i in 0..instrs.len().saturating_sub(2) {
            if matches!(instrs[i], Instruction::I32Const(_))
                && matches!(instrs[i + 1], Instruction::I32Const(_))
                && matches!(instrs[i + 2], Instruction::I32Add)
            {
                count += 1;
            }
        }
    }
    count
}

/// Behavioral differential gate (#238). When enabled (`original` is `Some`),
/// execute the original and optimized WASM through wasmtime and compare outputs.
/// HARD FAIL: on any divergence or inconclusive execution, write the ORIGINAL
/// (safe, unoptimized) bytes to `output_path` and return `Err` so the process
/// exits non-zero. A no-op when the gate is disabled (`original` is `None`).
#[allow(unused_variables)]
/// Write the optimized artifact ONLY if it passes authoritative WebAssembly
/// validation (#346).
///
/// `loom optimize` used to write whatever the encoder produced and print
/// "✅ Optimization complete!" over it. When the encoder dropped the data
/// count section while keeping the `memory.init` instructions that require it,
/// the result was a module no validator accepts — emitted with exit code 0.
/// Silent invalid output is the worst shape this can take: the next tool in
/// the chain reports the failure against ITS OWN input, so the blame lands
/// downstream of the tool that actually broke the module.
///
/// `loom_core::optimize::optimize_module` has carried exactly this gate since
/// #257, described there as the systemic guarantee that loom can NEVER emit
/// structurally invalid wasm. The CLI does not go through that function — it
/// drives the passes directly (#345) — so it inherited none of it. This closes
/// that hole at the only point that matters: the write.
///
/// On failure the ORIGINAL input is written instead, when the original itself
/// validates, so the worst case is unoptimized-but-valid output rather than a
/// missing or corrupt file. The exit code is still non-zero: a caller that
/// checks it learns something went wrong, and a caller that ignores it still
/// gets a module that loads.
/// The solver budgets a run may override, as `(variable, value)` for those
/// set in the environment. Values that are not a number or a backend name are
/// reported as `"<set>"`, so a report never carries a path from the host.
fn loom_budgets_in_effect() -> serde_json::Map<String, serde_json::Value> {
    let mut m = serde_json::Map::new();
    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("LOOM_"))
        .collect();
    vars.sort();
    for (k, v) in vars {
        let shown = if v.parse::<u64>().is_ok() || matches!(v.as_str(), "z3" | "ordeal" | "both") {
            v
        } else {
            "<set>".to_string()
        };
        m.insert(k, serde_json::Value::String(shown));
    }
    m
}

/// Set when `optimize_command` leaves the module unoptimized under the #196
/// element guard (#345); reported as `module_skipped` in --stats-json.
static MODULE_SKIP_REASON: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// Build the `--stats-json` document from the process-wide counters.
fn stats_json_document() -> serde_json::Value {
    use loom_core::stats::Outcome;
    use serde_json::json;

    let acc = loom_core::stats::attempt_accounting();
    let coverage = loom_core::stats::coverage_summary();
    let (proven, kept, reverted) = acc.outcome_counts();

    let mut by_engine = serde_json::Map::new();
    for (engine, n) in acc.proven_by_engine() {
        by_engine.insert(engine.label().to_string(), json!(n));
    }
    let mut kept_by_reason = std::collections::BTreeMap::<String, u64>::new();
    let mut reverted_by_key = std::collections::BTreeMap::<String, u64>::new();
    let records: Vec<serde_json::Value> = acc
        .records
        .iter()
        .map(|r| {
            let mut rec = json!({ "pass": r.pass, "function": r.function });
            match &r.outcome {
                Outcome::Proven(engine) => {
                    rec["outcome"] = json!("proven");
                    rec["engine"] = json!(engine.label());
                }
                Outcome::KeptUnproven(reason) => {
                    *kept_by_reason.entry(reason.clone()).or_insert(0) += 1;
                    rec["outcome"] = json!("kept_unproven");
                    rec["reason"] = json!(reason);
                }
                Outcome::Reverted(key) => {
                    *reverted_by_key.entry(key.clone()).or_insert(0) += 1;
                    rec["outcome"] = json!("reverted");
                    rec["revert_key"] = json!(key);
                }
            }
            rec
        })
        .collect();

    let ob = loom_core::stats::obligation_counts();
    let deferred: u64 = ob.deferred_by_reason.values().sum();
    let outside: u64 = ob.outside_seam_by_site.values().sum();
    let offered = ob.both_agreed
        + ob.both_one_undecided
        + ob.both_disagreed
        + ob.seam_single_engine
        + deferred
        + outside;

    json!({
        "schema": "loom-stats/1",
        "loom_version": env!("CARGO_PKG_VERSION"),
        "verification_feature": cfg!(feature = "verification"),
        "module_skipped": MODULE_SKIP_REASON.get().copied(),
        "size_gate": SIZE_GATE.get().cloned(),
        "budgets_set": loom_budgets_in_effect(),
        "attempts": {
            "entered": acc.entered,
            "classified": acc.records.len(),
            "unclassified": acc.unclassified,
            "outcomes_without_entry": acc.outcomes_without_entry,
            "consistent": acc.is_consistent(),
        },
        "outcomes": {
            "proven": proven,
            "proven_by_engine": by_engine,
            "proven_certified": acc.proven_certified(),
            "kept_unproven": kept,
            "kept_unproven_by_reason": kept_by_reason,
            "reverted": reverted,
            "reverted_by_key": reverted_by_key,
        },
        // Reverts decided by a pass's own check (size guard, trap backstop,
        // structural-validity net). No validator attempt corresponds to them,
        // so they are not in `attempts` or `outcomes`.
        "pass_check_reverts_by_key": loom_core::stats::pass_revert_summary(),
        // The --stats text counters, for comparison.
        "text_counters": {
            "proven": coverage.proven,
            "kept_unproven": coverage.total_kept_unproven(),
            "reverted": coverage.reverted,
        },
        // Every translation-validation obligation that reached a solver,
        // by who decided it (D-20261217-loom-recheck). `both_*` only count
        // under LOOM_VERIFY_BACKEND=both; `rechecked_share` is both_agreed
        // over `total`.
        "obligations": {
            "total": offered,
            "both_agreed": ob.both_agreed,
            "both_one_undecided": ob.both_one_undecided,
            "both_disagreed": ob.both_disagreed,
            "seam_single_engine": ob.seam_single_engine,
            "z3_only_deferred_by_reason": ob.deferred_by_reason,
            "z3_only_outside_seam_by_site": ob.outside_seam_by_site,
            "rechecked_share": if offered == 0 { 0.0 } else { ob.both_agreed as f64 / offered as f64 },
        },
        "records": records,
    })
}

/// Write the `--proven-safe` access list (#581) for the module at `output`,
/// read back from disk so the hash covers the bytes that were written.
fn write_proven_safe(output: &str, path: &str) -> Result<()> {
    let wasm = fs::read(output).with_context(|| format!("Failed to read {output} back"))?;
    let list = proven_safe::analyze(&wasm)?;
    let text = serde_json::to_string_pretty(&list.to_json())
        .context("Failed to serialize --proven-safe")?;
    fs::write(path, text).with_context(|| format!("Failed to write --proven-safe to {path}"))?;
    println!(
        "✓ {} literal-address access(es) within {} bytes written to: {path}",
        list.accesses.len(),
        list.memory_min_bytes
    );
    if list.functions_with_nop > 0 {
        println!(
            "  {} function(s) containing nop were left out (synth numbers operators without nop)",
            list.functions_with_nop
        );
    }
    Ok(())
}

/// Under `LOOM_VERIFY_BACKEND=both`, a function whose obligation Z3 and
/// ordeal decided differently is reverted (the validator catches the
/// disagreement panic), so the output stays correct. The run still fails:
/// a disagreement is a solver or encoding bug to investigate, and a CI run
/// over a corpus must not pass over one.
fn fail_on_solver_disagreement(disagreed: u64) -> Result<()> {
    if disagreed == 0 {
        return Ok(());
    }
    Err(anyhow!(
        "{disagreed} translation-validation obligation(s) were proven by one solver and \
         disproven by the other (LOOM_VERIFY_BACKEND=both); the functions were reverted, \
         but the disagreement must be investigated"
    ))
}

/// Write the `--stats-json` document to `path`.
fn write_stats_json(path: &str) -> Result<()> {
    let doc = stats_json_document();
    let text = serde_json::to_string_pretty(&doc).context("Failed to serialize --stats-json")?;
    fs::write(path, text).with_context(|| format!("Failed to write --stats-json to {path}"))?;
    println!("✓ Validation stats written to: {path}");
    Ok(())
}

fn write_validated_output(
    output_path: &str,
    output_bytes: &[u8],
    wasm_to_validate: &[u8],
    original_input: &[u8],
) -> Result<()> {
    if let Err(e) = loom_core::encode::validate_output_bytes(wasm_to_validate) {
        eprintln!("error: the optimized module failed authoritative WebAssembly validation:");
        eprintln!("       {e}");
        // Fall back to the input, but only after proving the input itself is
        // valid wasm — a `.wat` input, or one that was already invalid, must
        // not be copied over the output path and presented as a module.
        let recovered = loom_core::encode::validate_output_bytes(original_input).is_ok()
            && fs::write(output_path, original_input).is_ok();
        if recovered {
            eprintln!("note: wrote the ORIGINAL module to {output_path} instead;");
            eprintln!("      nothing invalid was written, and nothing was optimized.");
        } else {
            eprintln!("note: no output was written.");
        }
        eprintln!("note: this is a loom bug — please report it with the input module.");
        return Err(anyhow!("refusing to emit a module that does not validate"));
    }
    fs::write(output_path, output_bytes).context("Failed to write output file")?;
    println!("✓ Written to: {}", output_path);
    Ok(())
}

/// The output-size gate's decision (#555), reported as `size_gate` in
/// --stats-json. Unset when no optimized output was produced.
static SIZE_GATE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();

/// Output-size gate (#555). Compares the optimized wasm with the input's wasm
/// size, records the decision, and returns true when the caller must write
/// the input instead: the optimized output is larger and `--allow-growth` was
/// not given. Both sizes exclude the attestation and facts sections, which
/// are added after this decision.
fn size_gate_keeps_input(input_len: usize, optimized_len: usize, allow_growth: bool) -> bool {
    let grew = optimized_len > input_len;
    let keep_input = grew && !allow_growth;
    let _ = SIZE_GATE.set(serde_json::json!({
        "input_bytes": input_len,
        "optimized_bytes": optimized_len,
        "allow_growth": allow_growth,
        "written": if keep_input { "input" } else { "optimized" },
    }));
    if keep_input {
        println!(
            "⚠️  Output-size gate: the optimized output is larger than the input \
             ({optimized_len} > {input_len} bytes); writing the input unchanged. \
             --allow-growth keeps the larger output (#555)"
        );
    } else if grew {
        println!(
            "⚠️  Output-size gate: the optimized output is larger than the input \
             ({optimized_len} > {input_len} bytes); kept because of --allow-growth (#555)"
        );
    }
    keep_input
}

/// The wasm encoding of the input: the bytes themselves for a binary input,
/// the `wat` crate's encoding for a WAT input. Loom's own parser and encoder
/// stay out of it, because the output is compared with these bytes.
fn input_as_wasm(input_bytes: &[u8], is_wat_input: bool) -> Result<Vec<u8>> {
    if is_wat_input {
        loom_core::parse::wat_to_wasm(std::str::from_utf8(input_bytes)?)
    } else {
        Ok(input_bytes.to_vec())
    }
}

/// Write the input unchanged to `output_path`, in the requested output format
/// (#345, #555). A binary input written as binary is copied byte for byte.
fn write_input_unchanged(
    output_path: &str,
    input_bytes: &[u8],
    is_wat_input: bool,
    output_wat: bool,
) -> Result<()> {
    let wasm_bytes = input_as_wasm(input_bytes, is_wat_input)?;
    let output_bytes = if !output_wat {
        wasm_bytes.clone()
    } else if is_wat_input {
        input_bytes.to_vec()
    } else {
        loom_core::encode::wasm_to_wat(input_bytes)?.into_bytes()
    };
    write_validated_output(output_path, &output_bytes, &wasm_bytes, input_bytes)
}

fn maybe_differential_gate(
    original: Option<&[u8]>,
    // Underscored: these are read only inside the `differential` cfg block
    // below, so without that feature they are genuinely unused. The
    // verification gate builds with `RUSTFLAGS: -D warnings`, which turned
    // three such warnings into hard errors and stopped `loom-cli` compiling
    // there at all — so every artifact whose evidence is a `cargo test -p
    // loom-cli` invocation failed, while being marked `verified`. The
    // warnings were long-standing and looked ignorable in a normal build;
    // they were only ever visible in the one environment that had not
    // completed a run in six weeks (#353).
    #[cfg_attr(not(feature = "differential"), allow(unused_variables))] optimized_wasm: &[u8],
    #[cfg_attr(not(feature = "differential"), allow(unused_variables))] output_path: &str,
) -> Result<()> {
    #[cfg_attr(not(feature = "differential"), allow(unused_variables))]
    let original = match original {
        Some(o) => o,
        None => return Ok(()),
    };
    #[cfg(feature = "differential")]
    {
        use loom_testing::differential::{DifferentialExecutor, ExecutionConfig};
        println!("🔬 Differential gate: executing original vs optimized...");
        // Use the `thorough` profile so the gate actually exercises wider exports
        // (up to 6 params) instead of skipping them — fewer false "inconclusive"
        // rejections on real modules. Strict certification still requires zero
        // skipped functions; this just widens what we can drive.
        let exec = DifferentialExecutor::with_config(ExecutionConfig::thorough())
            .context("Failed to initialize differential executor")?;
        let result = exec
            .test_pair(original, optimized_wasm)
            .context("Differential execution failed")?;
        println!("   {}", result.summary());
        if let Some(reason) = result.strict_failure_reason() {
            fs::write(output_path, original)
                .context("Failed to write original after differential rejection")?;
            println!("✗ Differential gate REJECTED — wrote ORIGINAL to {output_path}");
            return Err(anyhow!("differential gate rejected optimization: {reason}"));
        }
        println!(
            "✓ Differential gate: behavior preserved on {} executed export(s)",
            result.functions_tested
        );
    }
    Ok(())
}

/// What `optimize_and_write` put on disk. Every path that writes an output
/// returns one, so `optimize_command` can verify all of them in one place.
struct Written {
    /// The input as first read. Not read again later: the output may have
    /// replaced it.
    input: Vec<u8>,
    input_is_wat: bool,
    path: String,
    wat: bool,
    /// Original local index of each output function, when function DCE ran.
    kept: Option<Vec<u32>>,
}

/// Optimize, write the output and, with `--verify`, check what was written.
#[allow(clippy::too_many_arguments)]
fn optimize_command(
    input: String,
    output: Option<String>,
    output_wat: bool,
    show_stats: bool,
    run_verify: bool,
    add_attestation: bool,
    passes: Option<Vec<String>>,
    islands: usize,
    run_differential: bool,
    strip_component_type: bool,
    no_reachability_gc: bool,
    emit_facts: bool,
    allow_growth: bool,
) -> Result<()> {
    if !cfg!(feature = "verification") {
        eprintln!(
            "warning: this loom was built without a solver. It cannot prove a change, \
             so each pass takes back its changes to a function. Changes to the file as a whole, \
             such as removing unused functions, stay and are not proven."
        );
    }
    let written = optimize_and_write(
        input,
        output,
        output_wat,
        show_stats,
        run_verify,
        add_attestation,
        passes,
        islands,
        run_differential,
        strip_component_type,
        no_reachability_gc,
        emit_facts,
        allow_growth,
    )?;
    if run_verify {
        println!("\n🔍 Running verification...");
        // Read the output back from disk, so the encoder is covered too.
        let after = fs::read(&written.path).context("Failed to read the output back")?;
        run_verification(
            &input_as_wasm(&written.input, written.input_is_wat)?,
            &input_as_wasm(&after, written.wat)?,
            written.kept.as_deref(),
        )?;
    }
    println!("\n✅ Optimization complete!");
    Ok(())
}

/// Optimize the input and write the output.
#[allow(clippy::too_many_arguments)]
fn optimize_and_write(
    input: String,
    output: Option<String>,
    output_wat: bool,
    show_stats: bool,
    run_verify: bool,
    add_attestation: bool,
    passes: Option<Vec<String>>,
    islands: usize,
    run_differential: bool,
    strip_component_type: bool,
    no_reachability_gc: bool,
    emit_facts: bool,
    allow_growth: bool,
) -> Result<Written> {
    println!("🔧 LOOM Optimizer v{}", env!("CARGO_PKG_VERSION"));
    println!("Input: {}", input);

    if run_verify && islands > 1 {
        return Err(anyhow!(
            "--verify does not cover --islands {islands}; nothing was written. \
             Use one of the two"
        ));
    }

    // Determine input format
    let input_path = Path::new(&input);
    if !input_path.exists() {
        return Err(anyhow!("Input file not found: {}", input));
    }

    let is_wat_input = input_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s == "wat")
        .unwrap_or(false);

    // Read input file
    let input_bytes = fs::read(&input).context("Failed to read input file")?;

    // Check if this is a component (Phase 9)
    if !is_wat_input && input_bytes.len() >= 8 {
        // Check magic number for component format
        // Components have: 0x00 0x61 0x73 0x6d (magic) followed by 0x0d 0x00 0x01 0x00 (component version)
        if &input_bytes[0..4] == b"\0asm" && input_bytes[4] == 0x0d && input_bytes[5] == 0x00 {
            println!("🧩 Detected WebAssembly Component!");
            if run_verify {
                return Err(anyhow!(
                    "--verify does not cover components; nothing was written. \
                     Fuse the component into one module first, or verify the core \
                     modules inside it"
                ));
            }
            println!("📦 Attempting component optimization...");
            if emit_facts {
                // #231: the component pipeline encodes its core modules
                // internally and the fact source is not wired into it. Say so
                // rather than let --facts look like it did something.
                println!(
                    "⚠️  --facts is not wired into the component pipeline yet — \
                     no wsc.facts section will be emitted for this input (#231)."
                );
            }

            // Use component optimization
            let component_config = loom_core::ComponentOptimizeConfig {
                strip_component_type,
                reachability_gc: !no_reachability_gc,
            };
            match loom_core::optimize_component_with_config(&input_bytes, component_config) {
                Ok((optimized_bytes, stats)) => {
                    println!("\n📊 Component Optimization Results");
                    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
                    println!(
                        "Component:    {} → {} bytes ({})",
                        stats.original_size,
                        stats.optimized_size,
                        describe_change(stats.original_size, stats.optimized_size)
                    );
                    println!(
                        "Core modules: {} found, {} optimized, {} skipped, {} failed",
                        stats.module_count,
                        stats.modules_optimized,
                        stats.modules_skipped.len(),
                        stats.modules_failed.len()
                    );
                    if stats.original_module_size > 0 {
                        println!(
                            "Module size:  {} → {} bytes ({})",
                            stats.original_module_size,
                            stats.optimized_module_size,
                            describe_change(
                                stats.original_module_size,
                                stats.optimized_module_size
                            )
                        );
                    }
                    println!("Status:       {}", stats.message);

                    // #239 size breakdown — attribute the win by category.
                    let bd = &stats.size_breakdown;
                    println!("\n📐 Size Breakdown (component-level)");
                    println!(
                        "  Core module code:   {} → {} bytes",
                        bd.core_module_bytes_before, bd.core_module_bytes_after
                    );
                    println!(
                        "  Component types:    {} bytes ({})",
                        bd.component_type_bytes,
                        if bd.component_type_stripped {
                            "STRIPPED (--strip-component-type)"
                        } else if bd.component_type_bytes > 0 {
                            "preserved (default)"
                        } else {
                            "none"
                        }
                    );
                    println!(
                        "  Custom stripped:    {} bytes",
                        bd.custom_sections_stripped
                    );
                    if !bd.stripped_section_names.is_empty() {
                        println!(
                            "                      [{}]",
                            bd.stripped_section_names.join(", ")
                        );
                    }
                    // #239 Phase B — component-level reachability GC.
                    if bd.reachability_gc_applied {
                        println!(
                            "  Reachability GC:    {} unreferenced core export(s), \
                             {} unreachable function(s) removed",
                            bd.core_exports_pruned, bd.core_functions_removed
                        );
                    } else {
                        println!(
                            "  Reachability GC:    not applied (disabled, or the component \
                             graph could not be bounded)"
                        );
                    }
                    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

                    // Write optimized component
                    let output_path = output.unwrap_or_else(|| "output.wasm".to_string());
                    // #555: a component that optimization made larger is not
                    // written; the input component is, byte for byte.
                    let written = if size_gate_keeps_input(
                        input_bytes.len(),
                        optimized_bytes.len(),
                        allow_growth,
                    ) {
                        &input_bytes
                    } else {
                        &optimized_bytes
                    };
                    // #346: components go through the same gate. `validate`
                    // handles the component grammar as well as core modules.
                    write_validated_output(&output_path, written, written, &input_bytes)?;
                    return Ok(Written {
                        input: input_bytes,
                        input_is_wat: is_wat_input,
                        path: output_path,
                        wat: false,
                        kept: None,
                    });
                }
                Err(e) => {
                    println!("⚠️  Component optimization not available: {}", e);
                    println!("💡 Falling back to core module optimization...");
                }
            }
        }
    }

    // Parse WebAssembly module
    let start_parse = Instant::now();
    let mut module = if is_wat_input {
        println!("📄 Parsing WAT text format...");
        loom_core::parse::parse_wat(std::str::from_utf8(&input_bytes)?)
            .context("Failed to parse WAT file")?
    } else {
        println!("📦 Parsing WASM binary format...");
        loom_core::parse::parse_wasm(&input_bytes).context("Failed to parse WASM file")?
    };
    let parse_time = start_parse.elapsed();
    println!("✓ Parsed in {:?}", parse_time);

    if let Some((name, _)) = module
        .custom_sections
        .iter()
        .find(|(name, _)| loom_core::encode::is_linker_section(name))
    {
        anyhow::bail!(
            "unsupported section: {name:?}. It holds code offsets for the linker, and loom \
             changes them. Optimize the linked module, without --emit-relocs"
        );
    }

    // #196, #345: the same table guard as `optimize_module` and the component
    // optimizer. A table module whose type identity loom does not preserve is
    // not optimized: the output is the input, and the skip is reported on
    // stdout and in --stats-json.
    if let Err(reason) = loom_core::fused_optimizer::table_handling_is_sound(&module) {
        println!(
            "⚠️  Module not optimized: {}; output is the input unchanged (#345)",
            reason
        );
        let _ = MODULE_SKIP_REASON.set(reason);
        let output_path = output.unwrap_or_else(|| {
            if output_wat {
                "output.wat".to_string()
            } else {
                "output.wasm".to_string()
            }
        });
        write_input_unchanged(&output_path, &input_bytes, is_wat_input, output_wat)?;
        return Ok(Written {
            input: input_bytes,
            input_is_wat: is_wat_input,
            path: output_path,
            wat: output_wat,
            kept: None,
        });
    }

    // Original local index of each function kept by function DCE (#573).
    let mut dce_kept: Option<Vec<u32>> = None;

    // Capture the UNOPTIMIZED wasm for the behavioral differential gate (#238).
    let original_wasm: Option<Vec<u8>> = if run_differential {
        Some(input_as_wasm(&input_bytes, is_wat_input)?)
    } else {
        None
    };

    // Collect statistics before optimization
    let mut stats = OptimizationStats {
        instructions_before: count_instructions(&module),
        bytes_before: input_bytes.len(),
        constant_folds: count_constant_folds(&module),
        ..Default::default()
    };

    // Measure re-encoding baseline (parse → encode with no optimization)
    // This shows what size change comes from just re-encoding vs actual optimization
    if show_stats && !is_wat_input {
        if let Ok(reencoded) = loom_core::encode::encode_wasm(&module) {
            stats.reencoding_bytes = Some(reencoded.len());
        }
    }

    // Apply optimizations
    println!("⚡ Optimizing...");
    let start_opt = Instant::now();

    // Island-model dispatch (issue #71). When --islands N is >1, hand off to
    // the parallel harness. The harness runs the first N entries of
    // DEFAULT_ISLANDS concurrently, validates each, and picks the smallest.
    // This intentionally ignores --passes: the islands carry their own pass
    // orderings, and combining the two would defeat the point of the
    // comparison.
    if islands > 1 {
        let fleet = loom_core::islands::DEFAULT_ISLANDS;
        let n = islands.min(fleet.len());
        if islands > fleet.len() {
            println!(
                "  Note: requested {} islands but only {} are defined; running {}.",
                islands,
                fleet.len(),
                n
            );
        }
        println!("🏝️  Running {} optimization islands in parallel...", n);
        module = loom_core::islands::optimize_module_islands(&module, &fleet[..n])
            .context("Island-model optimization failed")?;
        stats.optimization_time_ms = start_opt.elapsed().as_millis();
        println!("✓ Islands optimized in {} ms", stats.optimization_time_ms);

        // Collect post-optimization stats
        stats.instructions_after = count_instructions(&module);

        // #242: drop stale .debug_* (code offsets changed under optimization).
        loom_core::fused_optimizer::strip_debug_sections(&mut module);

        // #555 output-size gate, decided before facts are added.
        let optimized_len = loom_core::encode::encode_wasm(&module)
            .context("Failed to encode the optimized module")?
            .len();
        let input_wasm_len = input_as_wasm(&input_bytes, is_wat_input)?.len();
        if size_gate_keeps_input(input_wasm_len, optimized_len, allow_growth) {
            let output_path = output.unwrap_or_else(|| {
                if output_wat {
                    "output.wat".to_string()
                } else {
                    "output.wasm".to_string()
                }
            });
            write_input_unchanged(&output_path, &input_bytes, is_wat_input, output_wat)?;
            if show_stats {
                stats.bytes_after = optimized_len;
                stats.print();
            }
            return Ok(Written {
                input: input_bytes,
                input_is_wat: is_wat_input,
                path: output_path,
                wat: output_wat,
                kept: None,
            });
        }

        // Skip the serial pipeline below — the islands already ran a full
        // pass sequence on the winning module. Jump directly to encoding.
        let output_bytes = if output_wat {
            println!("📝 Encoding to WAT format...");
            loom_core::encode::encode_wat(&module)
                .context("Failed to encode to WAT")?
                .into_bytes()
        } else {
            println!("📦 Encoding to WASM binary...");
            // #231 fact SOURCE: derive the facts from the island WINNER, here,
            // immediately before the encode that consumes them — the operator
            // keying is only valid against the body being encoded.
            if emit_facts {
                module.facts = loom_core::facts::collect_module_facts(&module);
                println!("🔖 {} proof-carrying fact(s) collected", module.facts.len());
            }
            loom_core::encode::encode_wasm_with_facts(&module, emit_facts)
                .context("Failed to encode to WASM")?
        };
        stats.bytes_after = output_bytes.len();

        let output_path = output.unwrap_or_else(|| {
            if output_wat {
                "output.wat".to_string()
            } else {
                "output.wasm".to_string()
            }
        });
        if run_differential {
            let opt_wasm = if output_wat {
                loom_core::encode::encode_wasm(&module)
                    .context("Failed to encode optimized module for differential gate")?
            } else {
                output_bytes.clone()
            };
            maybe_differential_gate(original_wasm.as_deref(), &opt_wasm, &output_path)?;
        }
        // #346: validate before writing. For WAT output the bytes on disk are
        // text, so the WASM encoding is what gets validated.
        let validate_bytes = if output_wat {
            loom_core::encode::encode_wasm(&module)
                .context("Failed to encode optimized module for output validation")?
        } else {
            output_bytes.clone()
        };
        write_validated_output(&output_path, &output_bytes, &validate_bytes, &input_bytes)?;

        if show_stats {
            stats.print();
        }

        // Suppress unused-variable warnings for branches that the
        // island path doesn't exercise (verification, attestation are
        // still meaningful TODOs for island mode but out of scope for
        // this PR — the per-island Z3 + stack gates already ran inside
        // each optimization pass).
        let _ = add_attestation;
        return Ok(Written {
            input: input_bytes,
            input_is_wat: is_wat_input,
            path: output_path,
            wat: output_wat,
            kept: None,
        });
    }

    // Determine which passes to run
    let enabled_passes = passes
        .as_ref()
        .map(|p| p.iter().map(|s| s.as_str()).collect::<Vec<&str>>());

    // Helper to check if a pass is enabled
    let should_run = |pass_name: &str| -> bool {
        enabled_passes
            .as_ref()
            .is_none_or(|passes| passes.contains(&pass_name))
    };

    // Helper to track pass stats
    let mut track_pass = |name: &str, before: usize, after: usize| {
        if show_stats {
            stats.pass_stats.push(PassStats {
                name: name.to_string(),
                instructions_before: before,
                instructions_after: after,
                reduction: before as i64 - after as i64,
            });
        }
    };

    // Run selected passes in optimal order with tracking
    // Directize early — resolves call_indirect → direct call before
    // inline, so the inliner sees a strictly larger set of direct calls
    // it can fold through. Conservative: skips the entire module if any
    // function contains an Unknown instruction (which is how the parser
    // represents table.set / .fill / .copy / .init / .grow today), and
    // skips individual call_indirect sites whose constant table index
    // can't be resolved to a unique function via the element section.
    if should_run("directize") {
        println!("  Running: directize");
        let before = count_instructions(&module);
        loom_core::optimize::directize(&mut module).context("Directize failed")?;
        let after = count_instructions(&module);
        track_pass("directize", before, after);
    }

    if should_run("inline") {
        println!("  Running: inline");
        let before = count_instructions(&module);
        // #555: without --allow-growth, inline within the default growth budget.
        if allow_growth {
            loom_core::optimize::inline_functions(&mut module)
        } else {
            loom_core::optimize::inline_functions_within_budget(
                &mut module,
                loom_core::optimize::DEFAULT_INLINE_GROWTH_BUDGET_PCT,
            )
        }
        .context("Function inlining failed")?;
        let after = count_instructions(&module);
        track_pass("inline", before, after);
    }

    // #219: dissolve the u64 ABI carrier the inline leaves behind (scalar-forward
    // the single-assignment carrier to its unpack sites, then SROA). Runs right
    // after inline so the carrier is fresh; downstream dce/dead-locals reap it.
    if should_run("forward-carrier") {
        println!("  Running: forward-carrier");
        let before = count_instructions(&module);
        loom_core::optimize::forward_carrier_locals(&mut module)
            .context("Carrier forwarding failed")?;
        let after = count_instructions(&module);
        track_pass("forward-carrier", before, after);
    }

    // Narrow unsigned 64-bit division of zero-extended 32-bit values to 32
    // bits. After forward-carrier, which can bring an `i64.extend_i32_u` to the
    // division it feeds.
    if should_run("narrow-div") {
        println!("  Running: narrow-div");
        let before = count_instructions(&module);
        loom_core::optimize::narrow_division(&mut module).context("Division narrowing failed")?;
        let after = count_instructions(&module);
        track_pass("narrow-div", before, after);
    }

    // loom#228: whole-function (module-level) dead-function elimination.
    // Multi-site inlining duplicates a callee's body into each caller and
    // leaves the ORIGINAL orphaned; the body-level `dce` (eliminate_dead_code)
    // is intra-function and never removes a whole function, so the orphan
    // survived every `loom optimize` run and grew the module. Run it right
    // after `inline` so the orphan is gone before downstream passes touch it.
    // eliminate_dead_functions keeps exports, the start function, and every
    // element-segment (indirect-call table) target live — conservative on a
    // parse failure — so it can never drop a reachable function (#196).
    if should_run("dce-functions") {
        println!("  Running: dce-functions");
        let before = count_instructions(&module);
        let before_dce = module.functions.len();
        let kept = loom_core::fused_optimizer::eliminate_dead_functions_kept(&mut module)
            .context("Whole-function DCE failed")?;
        let removed = kept.as_ref().map_or(0, |k| before_dce - k.len());
        dce_kept = kept;
        if removed > 0 {
            println!("    removed {removed} dead function(s)");
        }
        let after = count_instructions(&module);
        track_pass("dce-functions", before, after);
    }

    if should_run("precompute") {
        println!("  Running: precompute");
        let before = count_instructions(&module);
        loom_core::optimize::precompute(&mut module).context("Precompute failed")?;
        let after = count_instructions(&module);
        track_pass("precompute", before, after);
    }

    if should_run("constant-folding") {
        println!("  Running: constant-folding");
        let before = count_instructions(&module);
        loom_core::optimize::constant_folding(&mut module).context("Constant folding failed")?;
        let after = count_instructions(&module);
        track_pass("constant-folding", before, after);
    }

    // Canonicalize early so downstream passes (CSE, branches, dce) see
    // the if/else → select form and the local.tee normal form.
    if should_run("canonicalize") {
        println!("  Running: canonicalize");
        let before = count_instructions(&module);
        loom_core::optimize::canonicalize(&mut module).context("Canonicalize failed")?;
        let after = count_instructions(&module);
        track_pass("canonicalize", before, after);
    }

    // ægraph-based optimization. Runs AFTER canonicalize (canonical
    // operand order makes pattern matching deterministic) and BEFORE
    // peephole-synth (so the egraph engine gets first crack at identity
    // folds — the substrate is richer than peephole's linear pattern
    // matcher). Default-on as of v1.1.0: cost-driven extraction (Track B)
    // plus the widened i64/commutativity rule set (Track C) make it a
    // net-neutral-or-better pass on the corpus. Each function is reverted
    // untouched unless extraction is strictly shorter, so default-on
    // cannot regress output — see egraph_optimize_body.
    if should_run("egraph") {
        println!("  Running: egraph");
        let before = count_instructions(&module);
        loom_core::optimize::egraph_optimize(&mut module).context("egraph_optimize failed")?;
        let after = count_instructions(&module);
        track_pass("egraph", before, after);
    }

    // Souper-shaped peephole synthesis (PR-L2): hand-curated arithmetic
    // identity rules (12 candidates). Runs AFTER canonicalize (so the
    // canonical operand-order is in place) and BEFORE cse (so the
    // identity-eliminated forms feed CSE's value-numbering).
    if should_run("peephole-synth") {
        println!("  Running: peephole-synth");
        let before = count_instructions(&module);
        loom_core::peephole_synth::apply_peephole_synth(&mut module)
            .context("Peephole synthesis failed")?;
        let after = count_instructions(&module);
        track_pass("peephole-synth", before, after);
    }

    if should_run("cse") {
        println!("  Running: cse");
        let before = count_instructions(&module);
        loom_core::optimize::eliminate_common_subexpressions_enhanced(&mut module)
            .context("CSE failed")?;
        let after = count_instructions(&module);
        track_pass("cse", before, after);
    }

    if should_run("advanced") {
        println!("  Running: advanced");
        let before = count_instructions(&module);
        loom_core::optimize::optimize_advanced_instructions(&mut module)
            .context("Advanced instruction optimization failed")?;
        let after = count_instructions(&module);
        track_pass("advanced", before, after);
    }

    if should_run("branches") {
        println!("  Running: branches");
        let before = count_instructions(&module);
        loom_core::optimize::simplify_branches(&mut module)
            .context("Branch simplification failed")?;
        let after = count_instructions(&module);
        track_pass("branches", before, after);
    }

    if should_run("dce") {
        println!("  Running: dce");
        let before = count_instructions(&module);
        loom_core::optimize::eliminate_dead_code(&mut module).context("DCE failed")?;
        let after = count_instructions(&module);
        track_pass("dce", before, after);
    }

    if should_run("merge-blocks") {
        println!("  Running: merge-blocks");
        let before = count_instructions(&module);
        loom_core::optimize::merge_blocks(&mut module).context("Block merging failed")?;
        let after = count_instructions(&module);
        track_pass("merge-blocks", before, after);
    }

    if should_run("vacuum") {
        println!("  Running: vacuum");
        let before = count_instructions(&module);
        loom_core::optimize::vacuum(&mut module).context("Vacuum cleanup failed")?;
        let after = count_instructions(&module);
        track_pass("vacuum", before, after);
    }

    if should_run("simplify-locals") {
        println!("  Running: simplify-locals");
        let before = count_instructions(&module);
        loom_core::optimize::simplify_locals(&mut module).context("SimplifyLocals failed")?;
        let after = count_instructions(&module);
        track_pass("simplify-locals", before, after);
    }

    if should_run("dead-stores") {
        println!("  Running: dead-stores");
        let before = count_instructions(&module);
        loom_core::optimize::eliminate_dead_stores(&mut module)
            .context("Dead-store elimination failed")?;
        let after = count_instructions(&module);
        track_pass("dead-stores", before, after);
    }

    if should_run("dead-locals") {
        println!("  Running: dead-locals");
        let before = count_instructions(&module);
        loom_core::optimize::eliminate_dead_locals(&mut module)
            .context("Dead-local elimination failed")?;
        let after = count_instructions(&module);
        track_pass("dead-locals", before, after);
    }

    // Final vacuum sweep: dead-stores neutralizes LocalSet → Drop and
    // dead-locals neutralizes LocalSet/LocalTee. The peephole inside
    // vacuum_instructions folds `pure_push; Drop` pairs (PR #99). But
    // the earlier vacuum runs BEFORE these passes, so the const+drop
    // pairs they create never get cleaned up by it. A second sweep
    // closes the loop. Trades ~tens of milliseconds for the bytes that
    // would otherwise survive as orphan `i32.const N; drop` residues
    // in functions matching the gale default-then-override pattern.
    if should_run("vacuum-final") {
        println!("  Running: vacuum-final");
        let before = count_instructions(&module);
        loom_core::optimize::vacuum(&mut module).context("Final vacuum failed")?;
        let after = count_instructions(&module);
        track_pass("vacuum-final", before, after);
    }

    // #242: loom has transformed the code, so any `.debug_*` (DWARF) sections —
    // whose line/info tables reference the original instruction offsets — are now
    // stale and would mislead a debugger. Drop them. (The `name` section is
    // remapped, not dropped, inside dce-functions when functions are renumbered.)
    let dropped_debug = loom_core::fused_optimizer::strip_debug_sections(&mut module);
    if dropped_debug > 0 {
        println!("  Dropped {} stale .debug_* section(s)", dropped_debug);
    }

    stats.optimization_time_ms = start_opt.elapsed().as_millis();
    println!("✓ Optimized in {} ms", stats.optimization_time_ms);

    // Collect statistics after optimization
    stats.instructions_after = count_instructions(&module);

    // #555 output-size gate, decided before attestation and facts are added.
    let optimized_len = loom_core::encode::encode_wasm(&module)
        .context("Failed to encode the optimized module")?
        .len();
    let input_wasm_len = input_as_wasm(&input_bytes, is_wat_input)?.len();
    if size_gate_keeps_input(input_wasm_len, optimized_len, allow_growth) {
        let output_path = output.unwrap_or_else(|| {
            if output_wat {
                "output.wat".to_string()
            } else {
                "output.wasm".to_string()
            }
        });
        write_input_unchanged(&output_path, &input_bytes, is_wat_input, output_wat)?;
        if show_stats {
            stats.bytes_after = optimized_len;
            stats.print();
        }
        return Ok(Written {
            input: input_bytes,
            input_is_wat: is_wat_input,
            path: output_path,
            wat: output_wat,
            kept: None,
        });
    }

    // No attestation section is written: the encoder strips every `wsc.*`
    // section, and a reproducible attestation is open work (#576). The flag
    // is accepted so existing command lines keep working.
    let _ = add_attestation;

    // Encode output
    let output_bytes = if output_wat {
        println!("📝 Encoding to WAT format...");
        loom_core::encode::encode_wat(&module)
            .context("Failed to encode to WAT")?
            .into_bytes()
    } else {
        println!("📦 Encoding to WASM binary...");
        if emit_facts {
            // #231 fact SOURCE: derive the facts from the FINAL module, here,
            // immediately before the encode that consumes them — no pass runs
            // in between, so no fact can be renumbered out from under its
            // operator.
            module.facts = loom_core::facts::collect_module_facts(&module);
            println!("🔖 {} proof-carrying fact(s) collected", module.facts.len());
            // #231: emit the wsc.facts custom section from module.facts, keyed
            // to the FINAL operator sequence this same call encodes.
            loom_core::encode::encode_wasm_with_facts(&module, true)
                .context("Failed to encode to WASM (with facts)")?
        } else {
            loom_core::encode::encode_wasm(&module).context("Failed to encode to WASM")?
        }
    };
    stats.bytes_after = output_bytes.len();

    // Write output file
    let output_path = output.unwrap_or_else(|| {
        if output_wat {
            "output.wat".to_string()
        } else {
            "output.wasm".to_string()
        }
    });
    // Behavioral differential gate (#238): on HARD FAIL this writes the original
    // to output_path and returns Err (non-zero exit) before the optimized write.
    if run_differential {
        let opt_wasm = if output_wat {
            loom_core::encode::encode_wasm(&module)
                .context("Failed to encode optimized module for differential gate")?
        } else {
            output_bytes.clone()
        };
        maybe_differential_gate(original_wasm.as_deref(), &opt_wasm, &output_path)?;
    }
    // #346: validate before writing. For WAT output the bytes on disk are
    // text, so the WASM encoding is what gets validated.
    let validate_bytes = if output_wat {
        loom_core::encode::encode_wasm(&module)
            .context("Failed to encode optimized module for output validation")?
    } else {
        output_bytes.clone()
    };
    write_validated_output(&output_path, &output_bytes, &validate_bytes, &input_bytes)?;

    // Show statistics if requested
    if show_stats {
        stats.print();
    }

    Ok(Written {
        input: input_bytes,
        input_is_wat: is_wat_input,
        path: output_path,
        wat: output_wat,
        kept: dce_kept,
    })
}

/// Printed with a counterexample: it can be a false alarm where `directize`
/// replaced a `call_indirect`, and looks the same as a real fault.
const REFUTED_HINT: &str = "  Do not use this output. If the input has a `call_indirect`, this can be a false alarm.
  To find out, run again without the `directize` pass, and use the result only if loom exits with 0:
    --passes inline,forward-carrier,narrow-div,dce-functions,precompute,constant-folding,canonicalize,egraph,peephole-synth,cse,advanced,branches,dce,merge-blocks,vacuum,simplify-locals,dead-stores,dead-locals,vacuum-final";

/// Check the written module against the input, function by function (#573).
/// Fails unless every function in the output is proven equivalent and every
/// module-level part maps back to the original.
fn run_verification(original: &[u8], written: &[u8], dce_kept: Option<&[u32]>) -> Result<()> {
    use loom_core::verify::{MODULE_LEVEL, check_written_module};

    println!("🔬 Checking every function against its original...");
    let check = check_written_module(original, written, dce_kept)?;
    let total = loom_core::parse::parse_wasm(original)?.functions.len();
    println!(
        "  {} of {} functions proven equivalent, {} removed as unreferenced, {} not verified, {} refuted",
        check.proven,
        total,
        check.removed,
        check
            .unverified
            .iter()
            .filter(|(i, _)| *i != MODULE_LEVEL)
            .count(),
        check.refuted.len()
    );
    let checked = check.proven + check.refuted.len();
    println!(
        "  checked {checked} of {} functions in the output",
        check.output_functions
    );
    for idx in &check.refuted {
        println!("  ❌ function {idx}: counterexample found");
    }
    if !check.refuted.is_empty() {
        println!("{REFUTED_HINT}");
    }
    const SHOWN: usize = 20;
    for (idx, reason) in check.unverified.iter().take(SHOWN) {
        if *idx == MODULE_LEVEL {
            println!("  ⚠️  module: {reason}");
        } else {
            println!("  ⚠️  function {idx}: not verified: {reason}");
        }
    }
    if check.unverified.len() > SHOWN {
        println!("  ... and {} more", check.unverified.len() - SHOWN);
    }
    if check.verified() && check.output_functions == 0 {
        println!(
            "  nothing to compare: the output has no functions. Declarations and constant data match"
        );
        Ok(())
    } else if check.verified() {
        println!("  ✅ every function proven equivalent (return values, globals, memory, traps)");
        Ok(())
    } else if !check.refuted.is_empty() {
        Err(anyhow!(
            "verification failed: {} function(s) refuted; the output may change program semantics",
            check.refuted.len()
        ))
    } else {
        Err(anyhow!(
            "verification incomplete: checked {checked} of {} functions, {} item(s) not verified; \
             the output is not proven equivalent",
            check.output_functions,
            check.unverified.len()
        ))
    }
}

/// Process exit code for `loom verify`.
///
/// `verify` has NO success path today, so this is the only code it can
/// produce. It is deliberately distinct from `1` (the code `main`'s
/// `Result` produces for an ordinary optimization failure) so a caller can
/// tell "this build cannot verify anything" apart from "verification ran
/// and rejected something" once Phase 5 makes the latter possible.
const EXIT_VERIFY_UNIMPLEMENTED: i32 = 2;

/// The `loom verify` placeholder (#332).
///
/// This subcommand used to print `✓ LOOM Verification`, never open the
/// file, and **exit 0** — for a `.wasm` passed where an ISLE file was
/// expected, for a file containing arbitrary garbage, for an empty file,
/// and for a path that did not exist at all. The `⚠️ not yet implemented`
/// line was present and honest, but it sat below the checkmark and never
/// reached the exit code, which is the only thing automation reads. Wiring
/// that into CI would have produced a check that was green forever over
/// nothing, in a tool whose entire claim is that it proves things.
///
/// So there is deliberately **no exit-0 path here**. Input validation runs
/// first and reports real errors, but passing it establishes only that the
/// argument is a plausible ISLE file — never that anything was verified.
/// The two outcomes are kept textually distinct for that reason: a
/// validation failure says `error:`, and a validated file still says
/// `warning: nothing was verified`. Both exit non-zero.
///
/// Everything goes to stderr; stdout stays empty so a caller redirecting it
/// gets nothing that could be mistaken for a result.
fn run_verify_placeholder(isle_file: &str) -> ! {
    let path = std::path::Path::new(isle_file);

    if !path.exists() {
        eprintln!("error: no such file: {}", isle_file);
        std::process::exit(EXIT_VERIFY_UNIMPLEMENTED);
    }
    if !path.is_file() {
        eprintln!("error: not a regular file: {}", isle_file);
        std::process::exit(EXIT_VERIFY_UNIMPLEMENTED);
    }
    if path.extension().and_then(|e| e.to_str()) != Some("isle") {
        eprintln!(
            "error: expected an ISLE rule file (.isle), got: {}",
            isle_file
        );
        eprintln!("note: `loom verify` checks ISLE rewrite rules, not wasm modules.");
        eprintln!("note: to optimize a wasm module, use `loom optimize`.");
        std::process::exit(EXIT_VERIFY_UNIMPLEMENTED);
    }
    // Prove the file is actually readable rather than merely present — a
    // path that stats but cannot be opened is exactly the kind of thing a
    // check should not pass over in silence.
    if let Err(e) = std::fs::read(path) {
        eprintln!("error: cannot read {}: {}", isle_file, e);
        std::process::exit(EXIT_VERIFY_UNIMPLEMENTED);
    }

    eprintln!(
        "warning: ISLE rule verification is not implemented yet (Phase 5); \
         nothing was verified."
    );
    eprintln!("note: {} was read but not checked.", isle_file);
    eprintln!("note: rule-level proofs today run in the test suite — see");
    eprintln!("      `cargo test -p loom-core --features verification`.");
    std::process::exit(EXIT_VERIFY_UNIMPLEMENTED);
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Optimize {
            input,
            output,
            wat,
            stats,
            stats_json,
            verify,
            #[cfg(feature = "attestation")]
            attestation,
            passes,
            islands,
            #[cfg(feature = "differential")]
            differential,
            strip_component_type,
            no_reachability_gc,
            facts,
            allow_growth,
            proven_safe,
        }) => {
            if proven_safe.is_some() && wat {
                return Err(anyhow!(
                    "--proven-safe describes binary output; it cannot be combined with --wat"
                ));
            }
            // The same default optimize_command writes to.
            let output_path_for_list = output.clone().unwrap_or_else(|| "output.wasm".to_string());
            #[cfg(feature = "attestation")]
            let add_attestation = attestation;
            #[cfg(not(feature = "attestation"))]
            let add_attestation = false;
            #[cfg(feature = "differential")]
            let run_differential = differential;
            #[cfg(not(feature = "differential"))]
            let run_differential = false;
            optimize_command(
                input,
                output,
                wat,
                stats,
                verify,
                add_attestation,
                passes,
                islands,
                run_differential,
                strip_component_type,
                no_reachability_gc,
                facts,
                allow_growth,
            )?;
            if let Some(path) = stats_json {
                write_stats_json(&path)?;
            }
            if let Some(path) = proven_safe {
                write_proven_safe(output_path_for_list.as_str(), &path)?;
            }
            fail_on_solver_disagreement(loom_core::stats::obligation_counts().both_disagreed)?;
        }

        Some(Commands::Verify { isle_file }) => {
            run_verify_placeholder(&isle_file);
        }

        Some(Commands::Version) => {
            println!("LOOM v{}", env!("CARGO_PKG_VERSION"));
            println!("Formally Verified WebAssembly Optimizer");
            println!();
            println!("Project: https://github.com/pulseengine/loom");
            println!("License: Apache-2.0");
        }

        None => {
            println!("LOOM - Formally Verified WebAssembly Optimizer");
            println!();
            println!("Usage: loom <COMMAND>");
            println!();
            println!("Commands:");
            println!("  optimize    Optimize a WebAssembly module");
            println!("  verify      Verify ISLE optimization rules (not yet implemented)");
            println!("  version     Show version information");
            println!("  help        Print this message or the help of a subcommand");
            println!();
            println!("For more information, run: loom help");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    /// A disagreement fails the run; none does not.
    #[test]
    fn solver_disagreement_fails_the_run() {
        assert!(fail_on_solver_disagreement(0).is_ok());
        let e = fail_on_solver_disagreement(2).unwrap_err().to_string();
        assert!(
            e.starts_with("2 translation-validation obligation(s)"),
            "{e}"
        );
    }

    use super::*;
    use std::fs;

    #[test]
    fn test_cli_builds() {
        // Basic test that CLI compiles and Parser derives work
        let _cli = Cli::parse_from(["loom", "version"]);
    }

    #[test]
    fn test_optimize_command_wat_input() {
        // Create temporary input file
        let input_wat = r#"(module
  (func $add_constants (result i32)
    i32.const 10
    i32.const 32
    i32.add
  )
)"#;
        let temp_dir = std::env::temp_dir();
        let input_path = temp_dir.join("test_cli_input.wat");
        let output_path = temp_dir.join("test_cli_output.wasm");

        fs::write(&input_path, input_wat).unwrap();

        // Run optimization
        let result = optimize_command(
            input_path.to_string_lossy().to_string(),
            Some(output_path.to_string_lossy().to_string()),
            false,
            false,
            false,
            false, // attestation
            None,
            1,     // islands: serial path
            false, // run_differential
            false, // strip_component_type
            false, // no_reachability_gc
            false, // emit_facts
            false, // allow_growth
        );

        assert!(result.is_ok(), "Optimization should succeed");

        // Check output exists
        assert!(output_path.exists(), "Output file should exist");

        // Clean up
        let _ = fs::remove_file(&input_path);
        let _ = fs::remove_file(&output_path);
    }

    #[test]
    fn test_optimize_with_stats() {
        // Test that stats flag doesn't cause errors
        let input_wat = r#"(module
  (func $add (result i32)
    i32.const 5
    i32.const 10
    i32.add
  )
)"#;
        let temp_dir = std::env::temp_dir();
        let input_path = temp_dir.join("test_cli_stats_input.wat");
        let output_path = temp_dir.join("test_cli_stats_output.wasm");

        fs::write(&input_path, input_wat).unwrap();

        let result = optimize_command(
            input_path.to_string_lossy().to_string(),
            Some(output_path.to_string_lossy().to_string()),
            false,
            true, // Enable stats
            false,
            false, // attestation
            None,
            1,     // islands: serial path
            false, // run_differential
            false, // strip_component_type
            false, // no_reachability_gc
            false, // emit_facts
            false, // allow_growth
        );

        assert!(result.is_ok(), "Optimization with stats should succeed");

        // Clean up
        let _ = fs::remove_file(&input_path);
        let _ = fs::remove_file(&output_path);
    }

    #[test]
    fn test_optimize_with_verification() {
        // Test that verify flag works
        let input_wat = r#"(module
  (func $test (result i32)
    i32.const 1
    i32.const 2
    i32.add
  )
)"#;
        let temp_dir = std::env::temp_dir();
        let input_path = temp_dir.join("test_cli_verify_input.wat");
        let output_path = temp_dir.join("test_cli_verify_output.wasm");

        fs::write(&input_path, input_wat).unwrap();

        let result = optimize_command(
            input_path.to_string_lossy().to_string(),
            Some(output_path.to_string_lossy().to_string()),
            false,
            false,
            true,  // Enable verification
            false, // attestation
            None,
            1,     // islands: serial path
            false, // run_differential
            false, // strip_component_type
            false, // no_reachability_gc
            false, // emit_facts
            false, // allow_growth
        );

        assert!(
            result.is_ok(),
            "Optimization with verification should succeed"
        );

        // Clean up
        let _ = fs::remove_file(&input_path);
        let _ = fs::remove_file(&output_path);
    }

    #[test]
    fn test_optimize_wat_output() {
        // Test WAT output format
        let input_wat = r#"(module
  (func $test (result i32)
    i32.const 100
    i32.const 200
    i32.add
  )
)"#;
        let temp_dir = std::env::temp_dir();
        let input_path = temp_dir.join("test_cli_wat_output_input.wat");
        let output_path = temp_dir.join("test_cli_wat_output_output.wat");

        fs::write(&input_path, input_wat).unwrap();

        let result = optimize_command(
            input_path.to_string_lossy().to_string(),
            Some(output_path.to_string_lossy().to_string()),
            true, // WAT output
            false,
            false,
            false, // attestation (disabled for WAT)
            None,
            1,     // islands: serial path
            false, // run_differential
            false, // strip_component_type
            false, // no_reachability_gc
            false, // emit_facts
            false, // allow_growth
        );

        assert!(
            result.is_ok(),
            "Optimization with WAT output should succeed"
        );

        // Check that output is valid WAT
        let output_content = fs::read_to_string(&output_path).unwrap();
        assert!(
            output_content.contains("i32.const 300"),
            "WAT should contain optimized constant 300"
        );

        // Clean up
        let _ = fs::remove_file(&input_path);
        let _ = fs::remove_file(&output_path);
    }

    #[test]
    fn test_count_instructions() {
        use loom_core::{Function, FunctionSignature, Instruction, Module, ValueType};

        let module = Module {
            functions: vec![Function {
                name: None,
                signature: FunctionSignature {
                    params: vec![],
                    results: vec![ValueType::I32],
                },
                locals: vec![],
                instructions: vec![
                    Instruction::I32Const(10),
                    Instruction::I32Const(32),
                    Instruction::I32Add,
                    Instruction::End,
                ],
            }],
            memories: vec![],
            tables: vec![],
            globals: vec![],
            types: vec![],
            exports: vec![],
            imports: vec![],
            data_segments: vec![],
            element_section_bytes: None,
            start_function: None,
            custom_sections: vec![],
            type_section_bytes: None,
            global_section_bytes: None,
            facts: Vec::new(),
        };

        let count = count_instructions(&module);
        assert_eq!(count, 4, "Should count 4 instructions");
    }

    #[test]
    fn test_count_constant_folds() {
        use loom_core::{Function, FunctionSignature, Instruction, Module, ValueType};

        let module = Module {
            functions: vec![Function {
                name: None,
                signature: FunctionSignature {
                    params: vec![],
                    results: vec![ValueType::I32],
                },
                locals: vec![],
                instructions: vec![
                    Instruction::I32Const(10),
                    Instruction::I32Const(32),
                    Instruction::I32Add,
                    Instruction::I32Const(5),
                    Instruction::I32Const(7),
                    Instruction::I32Add,
                    Instruction::End,
                ],
            }],
            memories: vec![],
            tables: vec![],
            globals: vec![],
            types: vec![],
            exports: vec![],
            imports: vec![],
            data_segments: vec![],
            element_section_bytes: None,
            start_function: None,
            custom_sections: vec![],
            type_section_bytes: None,
            global_section_bytes: None,
            facts: Vec::new(),
        };

        let count = count_constant_folds(&module);
        assert_eq!(count, 2, "Should find 2 constant folding opportunities");
    }

    #[test]
    fn test_describe_change_names_the_direction() {
        // #554: growth used to print as "-17.9% reduction".
        assert_eq!(describe_change(10, 5), "50.0% reduction");
        assert_eq!(describe_change(100, 25), "75.0% reduction");
        assert_eq!(describe_change(154043, 181652), "+17.9% growth");
        assert_eq!(describe_change(4799493, 5448897), "+13.5% growth");
        assert_eq!(describe_change(0, 0), "no change");
        assert_eq!(describe_change(7, 7), "no change");
        assert_eq!(describe_change(0, 3), "growth from 0");
        // A change below 0.05% still names its direction.
        assert_eq!(describe_change(100000, 100001), "+0.0% growth");
        assert_eq!(describe_change(100001, 100000), "0.0% reduction");
    }

    /// The #346 backstop, tested directly on its refusal path.
    ///
    /// The integration sweep asserts "success implies the artifact validates",
    /// which holds trivially while the encoder is correct — so it cannot fail
    /// if the gate is deleted. This can: it hands the gate bytes that are
    /// definitely invalid and asserts the three things that must follow.
    ///
    /// Before #346 the CLI had no such gate at all: `fs::write` was called on
    /// whatever the encoder returned, and "✅ Optimization complete!" was
    /// printed over it.
    #[test]
    fn the_output_gate_refuses_invalid_bytes_and_restores_the_original() {
        // Valid: (module) — the 8-byte preamble is a complete empty module.
        const VALID: &[u8] = &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        // Invalid: right magic, but a truncated type section header.
        const INVALID: &[u8] = &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x7f];
        assert!(loom_core::encode::validate_output_bytes(VALID).is_ok());
        assert!(
            loom_core::encode::validate_output_bytes(INVALID).is_err(),
            "the negative fixture must actually be invalid, or this test \
             asserts nothing"
        );

        let dir = std::env::temp_dir().join(format!("loom-346-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        let out_path = dir.join("out.wasm");
        let out_str = out_path.to_str().unwrap();

        let result = write_validated_output(out_str, INVALID, INVALID, VALID);

        assert!(
            result.is_err(),
            "the gate accepted bytes that do not validate; exit 0 over an \
             invalid module is exactly the #346 defect"
        );
        let written = std::fs::read(&out_path).expect("the gate must leave a valid file behind");
        assert_ne!(
            written, INVALID,
            "the invalid bytes were written to the output path"
        );
        assert_eq!(
            written, VALID,
            "the gate must fall back to the original module so the worst case \
             is unoptimized-but-valid output, never a corrupt artifact"
        );

        let _ = std::fs::remove_file(&out_path);
    }

    /// The positive control: valid bytes must be written unchanged. Without
    /// this, a gate that refused everything would pass the test above.
    #[test]
    fn the_output_gate_writes_valid_bytes_unchanged() {
        const VALID: &[u8] = &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        let dir = std::env::temp_dir().join(format!("loom-346-unit-ok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        let out_path = dir.join("ok.wasm");
        let out_str = out_path.to_str().unwrap();

        write_validated_output(out_str, VALID, VALID, VALID).expect("valid output must be written");
        assert_eq!(
            std::fs::read(&out_path).expect("read back"),
            VALID,
            "valid output must reach disk byte-for-byte"
        );
        let _ = std::fs::remove_file(&out_path);
    }
}
