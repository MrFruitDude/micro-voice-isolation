mod diarize;
mod discover;
mod master;
mod nemotron;
mod separate;
mod speakers;
mod unmix;
mod vbx;

use anyhow::{Context, Result, ensure};
use base64::{engine::general_purpose::STANDARD, write::EncoderWriter};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{
    env, fs,
    io::{BufWriter, Cursor, Write},
    ops::Range,
    path::{Path, PathBuf},
    time::Instant,
};

const RATE: usize = 16000;
const SPEC: WavSpec = WavSpec {
    channels: 1,
    sample_rate: RATE as u32,
    bits_per_sample: 16,
    sample_format: SampleFormat::Int,
};
const TRACKS: [&str; 5] = ["original", "voice", "others", "noise", "studio"];

fn read(path: &Path, range: Option<Range<usize>>) -> Result<Vec<i16>> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(reader.spec() == SPEC, "expected mono 16 kHz 16-bit PCM WAV");
    let len = reader.duration() as usize;
    let range = range.unwrap_or(0..len);
    ensure!(range.end <= len, "range outside recording");
    if range.start > 0 {
        reader.seek(range.start as u32)?;
    }
    let pcm = reader
        .samples()
        .take(range.len())
        .collect::<Result<Vec<i16>, _>>()?;
    ensure!(pcm.len() == range.len(), "short WAV data");
    ensure!(!pcm.is_empty(), "empty recording");
    Ok(pcm)
}

fn wav(pcm: &[i16]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(44 + pcm.len() * 2);
    let mut writer = WavWriter::new(Cursor::new(&mut bytes), SPEC)?;
    for &v in pcm {
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(bytes)
}

fn quantize(x: f32) -> i16 {
    (32768. * x).round() as i16
}

// Quantize in the same domain as the input. If two estimates have
// opposite signs at full scale, keep the residual representable too.
fn split(sample: i16, near: f32, far: f32) -> [i16; 3] {
    let lo = i32::from(i16::MIN);
    let hi = i32::from(i16::MAX);
    let v = i32::from(quantize(near)).max(i32::from(sample) - 2 * hi);
    let left = i32::from(sample) - v;
    let o = i32::from(quantize(far)).clamp(lo.max(left - hi), hi.min(left - lo));
    [v as i16, o as i16, (left - o) as i16]
}

fn process(input: &Path, out: &Path, models: &Path) -> Result<()> {
    let start = Instant::now();
    ensure!(!out.exists(), "choose a new output directory");
    let original = read(input, None)?;
    let audio: Vec<_> = original.iter().map(|&x| f32::from(x) / 32768.).collect();
    let (near, far) = separate::separate(&audio, models)?;
    let inference = start.elapsed().as_secs_f64();
    let mut stems: [Vec<i16>; 3] = std::array::from_fn(|_| Vec::with_capacity(original.len()));
    for (i, &sample) in original.iter().enumerate() {
        for (track, value) in stems.iter_mut().zip(split(sample, near[i], far[i])) {
            track.push(value);
        }
    }
    let studio: Vec<_> = master::master(&near).into_iter().map(quantize).collect();
    let [voice, others, noise] = stems;
    let tracks = [original, voice, others, noise, studio];
    save(out, &TRACKS, &tracks)?;
    let samples = tracks[0].len();
    let seconds = samples as f64 / RATE as f64;
    println!(
        "{samples} samples ({seconds:.3} s), separated in {inference:.3} s, saved in {:.3} s total",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn save(out: &Path, names: &[&str], tracks: &[Vec<i16>]) -> Result<()> {
    let samples = tracks[0].len();
    ensure!(
        names.len() == tracks.len() && tracks.iter().all(|t| t.len() == samples),
        "misaligned tracks"
    );
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)?;
    for (name, track) in names.iter().zip(tracks) {
        fs::write(out.join(format!("{name}.wav")), wav(track)?)?;
    }
    // Leave long recordings as WAVs. The standalone player embeds all
    // complete tracks, so offer a selection instead of unbounded HTML.
    if samples <= 300 * RATE {
        player(names, tracks, false, &out.join("listen.html"))?;
    } else {
        eprintln!("Use 'clip' to make a player for up to 5 minutes of this recording.");
    }
    Ok(())
}

fn player(names: &[&str], tracks: &[Vec<i16>], excerpt: bool, output: &Path) -> Result<()> {
    let (before, after) = include_str!("../listen.html")
        .split_once("__AUDIO_BUNDLE__")
        .context("missing player placeholder")?;
    let mut file = BufWriter::new(fs::File::create_new(output)?);
    if excerpt {
        file.write_all(
            before
                .replacen("<html ", "<html class=\"excerpt\" ", 1)
                .as_bytes(),
        )?;
    } else {
        file.write_all(before.as_bytes())?;
    }
    file.write_all(b"{")?;
    for (i, (key, audio)) in names.iter().zip(tracks).enumerate() {
        if i > 0 {
            file.write_all(b",")?;
        }
        write!(file, r#""{key}":""#)?;
        let mut encoder = EncoderWriter::new(&mut file, &STANDARD);
        encoder.write_all(&wav(audio)?)?;
        encoder.finish()?;
        drop(encoder);
        file.write_all(b"\"")?;
    }
    file.write_all(b"}")?;
    file.write_all(after.as_bytes())?;
    file.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    match args.as_slice() {
        [cmd, input, out, models, refs @ ..] if cmd == Path::new("speakers") => {
            speakers::run(input, out, models, refs)
        }
        [input, out, models] => process(input, out, models),
        [cmd, dir, from, to, out] if cmd == Path::new("clip") => {
            let index = |p: &Path| -> Result<usize> {
                let s: f64 = p.to_str().context("invalid time")?.parse()?;
                ensure!(s.is_finite() && s >= 0., "expected seconds");
                Ok((s * RATE as f64).round() as usize)
            };
            let (start, end) = (index(from)?, index(to)?);
            ensure!(
                start < end && end - start <= 300 * RATE,
                "select up to 300 seconds"
            );
            let n = speakers::NAMES
                .iter()
                .take_while(|key| dir.join(format!("{key}.wav")).exists())
                .count();
            let names = if n > 0 {
                speakers::names(n)
            } else {
                TRACKS.to_vec()
            };
            let tracks = names
                .iter()
                .map(|key| read(&dir.join(format!("{key}.wav")), Some(start..end)))
                .collect::<Result<Vec<_>>>()?;
            player(&names, &tracks, true, out)
        }
        _ => anyhow::bail!(
            "micro-studio INPUT.wav NEW_OUTPUT_DIR MODEL_DIR\n       micro-studio speakers INPUT.wav NEW_OUTPUT_DIR MODEL_DIR (auto | REFERENCE.wav ... | START:END ...)\n       micro-studio clip OUTPUT_DIR START_SECONDS END_SECONDS PLAYER.html"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_integer_tracks_reconstruct_even_at_full_scale() {
        for sample in [i16::MIN, -247, 0, 248, i16::MAX] {
            for v in [-1.2, -0.71, 0., 0.43, 1.1] {
                for o in [-1., -0.33, 0., 0.45, 1.] {
                    let sum: i32 = split(sample, v, o).into_iter().map(i32::from).sum();
                    assert_eq!(sum, i32::from(sample));
                }
            }
        }
    }

    #[test]
    fn mastering_preserves_silence_and_caps_peaks() {
        let mut audio = vec![0.; RATE];
        assert_eq!(master::master(&audio), audio);
        audio[RATE / 2] = 1.;
        assert!(master::master(&audio).iter().all(|v| v.abs() <= 0.94));
    }
}
