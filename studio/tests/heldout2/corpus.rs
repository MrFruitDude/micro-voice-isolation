//! Sealed holdout-02 manifest loader and integrity checker.
//! Trusts only the published manifest, exact decoded PCM, and strict
//! disjointness from holdout-01.
use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{Cursor, Write},
    path::Path,
};

pub const SOURCES: &str = include_str!("sources.tsv");
pub const PRIOR_SOURCES: &str = include_str!("../heldout/sources.tsv");

const SPEC: WavSpec = WavSpec {
    channels: 1,
    sample_rate: 16000,
    bits_per_sample: 16,
    sample_format: SampleFormat::Int,
};

pub fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn file_hash(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(
        &mut fs::File::open(path).with_context(|| path.display().to_string())?,
        &mut hash,
    )?;
    Ok(format!("{:x}", hash.finalize()))
}

pub fn wav(samples: &[i16]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    let mut writer = WavWriter::new(Cursor::new(&mut bytes), SPEC)?;
    for &v in samples {
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(bytes)
}

pub fn read(path: &Path) -> Result<Vec<i16>> {
    let mut file = WavReader::open(path).with_context(|| path.display().to_string())?;
    ensure!(file.spec() == SPEC, "invalid format in {}", path.display());
    Ok(file.samples().collect::<Result<_, _>>()?)
}

pub fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        ensure!(
            fs::read(path)? == bytes,
            "refusing to replace {}",
            path.display()
        );
    } else {
        fs::File::create_new(path)?.write_all(bytes)?;
    }
    Ok(())
}

pub fn verify(base: &Path, hashes: &str) -> Result<()> {
    for line in hashes.lines() {
        let (digest, file) = line.split_once("  ").context("malformed checksum")?;
        ensure!(
            file_hash(&base.join(file))? == digest,
            "checksum mismatch for {file}"
        );
    }
    Ok(())
}

pub struct Source<'a> {
    pub id: &'a str,
    pub credit: [&'a str; 3],
    pub digest: &'a str,
}

pub fn manifest(text: &str) -> Result<Vec<Source<'_>>> {
    let mut seen = HashSet::new();
    let mut sources = Vec::new();
    for line in text.lines().skip(1) {
        let cols: Vec<_> = line.split('\t').collect();
        ensure!(cols.len() == 10, "invalid manifest");
        let id = cols[0];
        ensure!(
            id.len() == 4
                && id.bytes().all(|b| b.is_ascii_digit())
                && matches!(
                    cols[1],
                    "2026-12-27" | "2026-12-28" | "2026-12-29" | "2026-12-30"
                ),
            "invalid talk or date"
        );
        ensure!(
            matches!(cols[2], "eng" | "deu")
                && cols[5].starts_with(&format!("https://media.ccc.de/v/40c3-{id}-"))
                && cols[6].starts_with(&format!(
                    "https://cdn.media.ccc.de/congress/2026/mp3/40c3-{id}-{}-",
                    cols[2]
                )),
            "invalid recording"
        );
        for i in [0, 3, 5, 6, 8, 9] {
            let key = cols[i].trim().to_lowercase();
            ensure!(
                !key.is_empty() && seen.insert((i, key)),
                "duplicate or missing source field at {id}"
            );
        }
        sources.push(Source {
            id,
            credit: [cols[4], cols[3], cols[5]],
            digest: cols[9],
        });
    }
    ensure!(sources.len() == 30, "expected 30 independent sources");
    Ok(sources)
}

pub fn verify_disjoint(current: &str, prior: &str) -> Result<()> {
    let mut prior_fields = HashSet::new();
    for line in prior.lines().skip(1) {
        let cols: Vec<_> = line.split('\t').collect();
        ensure!(cols.len() == 10, "invalid prior manifest");
        for i in [0, 3, 5, 6, 8, 9] {
            prior_fields.insert((i, cols[i].trim().to_lowercase()));
        }
    }
    for line in current.lines().skip(1) {
        let cols: Vec<_> = line.split('\t').collect();
        ensure!(cols.len() == 10, "invalid current manifest");
        for i in [0, 3, 5, 6, 8, 9] {
            let key = cols[i].trim().to_lowercase();
            ensure!(
                !prior_fields.contains(&(i, key)),
                "holdout-02 overlaps holdout-01 on column {i} at talk {}",
                cols[0]
            );
        }
    }
    Ok(())
}

pub fn load(data: &Path, sources: &[Source<'_>]) -> Result<Vec<Vec<i16>>> {
    let mut pcm = HashSet::new();
    sources
        .iter()
        .map(|s| {
            let path = data.join(format!("{}.wav", s.id));
            ensure!(
                file_hash(&path)? == s.digest,
                "not the frozen source {}",
                s.id
            );
            let samples = read(&path)?;
            ensure!(
                samples.len() == 256000 && pcm.insert(sha(&wav(&samples)?)),
                "truncated or repeated audio"
            );
            Ok(samples)
        })
        .collect()
}

#[test]
fn reject_repeats_and_earlier_dates() {
    let data = manifest(SOURCES).unwrap();
    assert!(manifest(&SOURCES.replace(data[0].credit[1], data[1].credit[1])).is_err());
    assert!(manifest(&SOURCES.replace(data[0].digest, data[1].digest)).is_err());
    assert!(manifest(&SOURCES.replacen("2026-12-27", "2026-12-22", 1)).is_err());
    assert!(manifest(&SOURCES.lines().take(30).collect::<Vec<_>>().join("\n")).is_err());
}

#[test]
fn reject_overlap_with_holdout_01() {
    verify_disjoint(SOURCES, PRIOR_SOURCES).unwrap();
    let cur = manifest(SOURCES).unwrap();
    let prev = manifest(PRIOR_SOURCES).unwrap();
    assert!(verify_disjoint(&SOURCES.replace(cur[0].id, prev[0].id), PRIOR_SOURCES).is_err());
    assert!(
        verify_disjoint(
            &SOURCES.replace(cur[0].credit[1], prev[0].credit[1]),
            PRIOR_SOURCES
        )
        .is_err()
    );
    assert!(
        verify_disjoint(&SOURCES.replace(cur[0].digest, prev[0].digest), PRIOR_SOURCES).is_err()
    );
}

#[test]
fn reject_changed_inputs() -> Result<()> {
    let only = &manifest(SOURCES)?[..1];
    let tmp = std::env::temp_dir().join(format!("micro-heldout2-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let path = tmp.join(format!("{}.wav", only[0].id));
    save(&path, &wav(&[11; 1000])?)?;
    assert!(load(&tmp, only).is_err());
    assert!(save(&path, b"replacement").is_err());
    fs::remove_file(path)?;
    fs::remove_dir(tmp)?;
    Ok(())
}
