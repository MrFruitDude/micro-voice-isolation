//! Sealed holdout-02 automatic speaker benchmark.
//! Disjoint from holdout-01; supports STUDIO_BIN to compare frozen baseline and candidate builds.
#[path = "heldout2/corpus.rs"]
mod corpus;
#[path = "heldout/fixtures.rs"]
mod fixtures;
#[path = "heldout/score.rs"]
mod score;

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use corpus::{file_hash, read, save, sha, verify, wav};
use fixtures::{MS, Scene};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const DESIGN: &str = include_str!("heldout2/benchmark.sha256");
const MODELS: &str = include_str!("../speakers.sha256");
const DIGEST: &str = "0e63e3bf1ce39f7f26acba75d46d0beea0b54422f9344d6cb56fd52427d1f14e";

fn studio_bin() -> PathBuf {
    env::var_os("STUDIO_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_micro-studio")))
}

fn env_path(key: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(
        env::var_os(key).with_context(|| format!("set {key}"))?,
    ))
}

fn discovery_rejection(log: &str) -> bool {
    [
        "no reliable solo turns found.",
        "no confident voice references.",
        "more than six candidate voices.",
    ]
    .iter()
    .any(|s| {
        log.lines()
            .any(|line| line.starts_with(&format!("Error: {s}")))
    })
}

fn json_file(path: &Path, data: &Value) -> Result<()> {
    save(path, &serde_json::to_vec_pretty(data)?)
}

// No adaptive retries. A completed trial is re-scored from its saved WAVs on
// resume. The hashes of the input, outputs and runtime must still match.
fn trial(
    bin: &Path,
    dir: &Path,
    models: &Path,
    scene: &Scene,
    enrollment: &[PathBuf],
) -> Result<(Value, Vec<Vec<i16>>)> {
    let auto = enrollment.is_empty();
    let name = if auto { "auto" } else { "enrolled" };
    let dst = dir.join(name);
    let receipt = dir.join(format!("{name}.json"));
    let log = dir.join(format!("{name}.log"));
    let input = dir.join("mix.wav");
    let (elapsed, rejected) = if receipt.exists() {
        let saved: Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        (
            saved["elapsed_ms"].as_u64().context("missing time")?,
            saved["rejected"].as_bool().context("missing status")?,
        )
    } else {
        ensure!(
            !dst.exists() && !log.exists(),
            "unfinished {}",
            dst.display()
        );
        let mut cmd = Command::new(bin);
        cmd.arg("speakers").arg(&input).arg(&dst).arg(models);
        if auto {
            cmd.arg("auto");
        } else {
            cmd.args(enrollment);
        }
        let start = Instant::now();
        let run = cmd.output()?;
        let ms = start.elapsed().as_millis() as u64;
        save(&log, &run.stderr)?;
        let msg = String::from_utf8_lossy(&run.stderr);
        ensure!(
            run.status.success()
                || (auto && run.status.code() == Some(1) && discovery_rejection(&msg)),
            "separator error in {}: {msg}",
            dir.display()
        );
        (ms, !run.status.success())
    };
    let mut tracks = Vec::new();
    let noise = if rejected {
        ensure!(
            !dst.exists() && discovery_rejection(&fs::read_to_string(&log)?),
            "invalid rejection"
        );
        // A rejection emits no audio. Do not claim that it reconstructed.
        scene.mix.clone()
    } else {
        ensure!(
            read(&dst.join("original.wav"))? == scene.mix,
            "input differs"
        );
        for i in 1..=6 {
            let path = dst.join(format!("speaker-{i}.wav"));
            if path.exists() {
                ensure!(i == tracks.len() + 1, "missing track");
                tracks.push(read(&path)?);
            }
        }
        ensure!(!tracks.is_empty(), "successful run with no outputs");
        read(&dst.join("noise.wav"))?
    };
    let report = score::score(&scene.refs, &scene.mix, &tracks, &noise)?;
    ensure!(report.mismatches == 0, "reconstruction failed");
    let mut speakers = Vec::new();
    for s in report.speakers {
        let gain = s
            .overlap_gain
            .context("no overlap for a benchmark speaker")?;
        speakers.push(json!({
            "output":s.output.map(|i|i+1),"gain":gain,"whole":s.whole_gain,"ms":s.overlap_ms,
            "overlap_db":s.overlap, "mix_db":s.overlap.unwrap()-gain, "whole_db":s.whole,
            "triple":s.triple_gain,"leak":s.solo_leak_db,"retention_db":s.retention_db,
        }));
    }
    let hashes = tracks
        .iter()
        .map(|t| Ok(sha(&wav(t)?)))
        .collect::<Result<Vec<_>>>()?;
    let result = json!({"mode":name,"elapsed_ms":elapsed,"found":tracks.len(),"rejected":rejected,
        "reconstructed":(!rejected).then_some(scene.mix.len()),"extra_db":report.extra_db,
        "tracks":speakers,"outputs_sha256":hashes,"remainder_sha256":if rejected{None}else{Some(sha(&wav(&noise)?))}});
    json_file(&receipt, &result)?;
    Ok((result, tracks))
}

fn excerpts(scene: &Scene, outputs: &[Vec<i16>]) -> Result<Value> {
    let mut audio = json!({});
    let at = scene.excerpt_ms * MS;
    let short = |x: &[i16]| -> Result<String> { Ok(STANDARD.encode(wav(&x[at..at + 3500 * MS])?)) };
    audio["mix"] = json!(short(&scene.mix)?);
    for (prefix, stems) in [("ref", scene.refs.as_slice()), ("out", outputs)] {
        for (i, stem) in stems.iter().enumerate() {
            audio[format!("{prefix}{}", i + 1)] = json!(short(stem)?);
        }
    }
    Ok(audio)
}

fn summary(cases: &[Value]) -> Value {
    let mut gains: Vec<_> = cases
        .iter()
        .flat_map(|c| c["tracks"].as_array().unwrap())
        .map(|s| s["gain"].as_f64().unwrap())
        .collect();
    gains.sort_by(f64::total_cmp);
    let n = gains.len();
    json!({"cases":cases.len(), "voices":n, "count_correct":cases.iter().filter(|c|c["expected"]==c["found"]).count(),
        "improved":gains.iter().filter(|&&x|x>0.).count(),
        "median_gain": (gains[(n-1)/2]+gains[n/2])/2.})
}

fn checkpoint() -> Result<bool> {
    if env::var_os("STUDIO_FLEET").is_none() {
        return Ok(true);
    }
    match Command::new("fleet")
        .args(["slot", "--checkpoint", "100"])
        .status()?
        .code()
    {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => anyhow::bail!("Fleet checkpoint failed"),
    }
}

#[test]
fn verify_protocol() -> Result<()> {
    ensure!(sha(DESIGN.as_bytes()) == DIGEST, "changed lock file");
    verify(Path::new("."), DESIGN)?;
    corpus::verify_disjoint(corpus::SOURCES, corpus::PRIOR_SOURCES)?;
    Ok(())
}

#[test]
fn only_known_discovery_failures_count_as_misses() {
    assert!(discovery_rejection(
        "Error: no reliable solo turns found. Provide a clean reference"
    ));
    assert!(!discovery_rejection("Error: opening ONNX model"));
}

#[test]
#[ignore = "requires 30 held-out clips, pinned weights and ONNX Runtime"]
fn benchmark() -> Result<()> {
    verify_protocol()?;
    let bin = studio_bin();
    let models = env_path("STUDIO_MODELS")?;
    let data = env_path("STUDIO_DATA")?;
    let out = env_path("STUDIO_TEST_DIR")?;
    verify(&models, MODELS)?;
    let sources = corpus::manifest(corpus::SOURCES)?;
    let clips = corpus::load(&data, &sources)?;
    let lock = json!({
        "protocol_sha256": DIGEST,
        "models_sha256": sha(MODELS.as_bytes()),
        "binary_sha256": file_hash(&bin)?,
        "runtime_sha256": file_hash(&env_path("ORT_DYLIB_PATH")?)?,
        "runner_sha256": sha(include_bytes!("heldout2.rs")),
    });
    if out.exists() {
        ensure!(
            out.join("lock.json").is_file(),
            "expected a fresh run directory or a matching lock"
        );
    }
    fs::create_dir_all(&out)?;
    json_file(&out.join("lock.json"), &lock)?;
    let mut cases = Vec::new();
    let mut preview = Vec::new();
    let mut diagnostic = Vec::new();
    let mut start = 0;
    for k in 0..12 {
        let n = if k < 6 { 2 } else { 3 };
        let scene = fixtures::fixture(k % 6, &clips[start..start + n])?;
        let id = format!("{:02}", k + 1);
        let dir = out.join(&id);
        fs::create_dir_all(&dir)?;
        let input = wav(&scene.mix)?;
        save(&dir.join("mix.wav"), &input)?;
        for (i, x) in scene.refs.iter().enumerate() {
            save(&dir.join(format!("source-{}.wav", i + 1)), &wav(x)?)?;
        }
        let completed = dir.join("auto.json").exists();
        let (mut result, outputs) = trial(&bin, &dir, &models, &scene, &[])?;
        result["id"] = json!(id);
        result["title"] = json!(fixtures::LABELS[k % 6]);
        result["seconds"] = json!(scene.mix.len() as f64 / 16000.);
        result["expected"] = json!(n);
        result["source_ids"] = json!(
            sources[start..start + n]
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>()
        );
        result["mix_sha256"] = json!(sha(&input));
        result["excerpt_ms"] = json!(scene.excerpt_ms);
        cases.push(result.clone());
        result["audio"] = excerpts(&scene, &outputs)?;
        preview.push(result);
        if k % 6 == 5 {
            let mut enrollment = Vec::new();
            for (j, x) in clips[start..start + n].iter().enumerate() {
                let file = dir.join(format!("enroll-{}.wav", j + 1));
                save(&file, &wav(&x[12000 * MS..])?)?;
                enrollment.push(file);
            }
            let (mut supplied, _) = trial(&bin, &dir, &models, &scene, &enrollment)?;
            supplied["id"] = json!(id);
            supplied["expected"] = json!(n);
            diagnostic.push(supplied);
        }
        start += n;
        eprintln!("Verified case {id} of 12");
        if !completed && k != 11 && !checkpoint()? {
            eprintln!("Yielded with a verified checkpoint. Resume the same output directory.");
            return Ok(());
        }
    }
    let report = json!({
        "lock": lock,
        "overall": summary(&cases),
        "pairs": summary(&cases[..6]),
        "trios": summary(&cases[6..]),
        "cases": cases,
        "enrolled": diagnostic,
    });
    json_file(&out.join("report.json"), &report)?;
    let credits: Vec<_> = sources.iter().map(|s| s.credit).collect();
    let escape = |x: String| x.replace('<', "\\u003c");
    let html = include_str!("../benchmark.html")
        .replace("__CREDITS__", &escape(serde_json::to_string(&credits)?))
        .replace("__REPORT__", &escape(serde_json::to_string(&preview)?));
    save(&out.join("listen.html"), html.as_bytes())?;
    println!("{}\n{}", out.display(), report["overall"]);
    Ok(())
}
