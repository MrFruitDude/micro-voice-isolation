//! The program must write what the library writes, however the bytes arrive.
use micro_voice_isolation::{Micro, Network, Settings};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

#[test]
fn program_matches_library() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let weights = format!("{dir}/weights/micro-32.nfw");
    let mut call = std::fs::read(format!("{dir}/tests/data/call.pcm")).unwrap();
    call.truncate(200_000);
    let samples: Vec<i16> = call.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
    let network = Network::from_bytes(&std::fs::read(&weights).unwrap()).unwrap();
    let mut filter = Micro::new(16_000, network, Settings::for_width(32)).unwrap();
    let mut want = Vec::new();
    filter.process(&samples, |x| want.extend(x.iter().flat_map(|v| v.to_le_bytes())));
    filter.finish(|x| want.extend(x.iter().flat_map(|v| v.to_le_bytes())));

    let mut child = Command::new(env!("CARGO_BIN_EXE_micro"))
        .arg(&weights)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut input, mut output) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
    let reader = std::thread::spawn(move || {
        let mut got = Vec::new();
        output.read_to_end(&mut got).unwrap();
        got
    });
    // Odd sizes split samples between reads. A lone byte at the end is not a sample.
    let mut rest = &call[..];
    for size in [1, 2, 3, 639, 1025, 8191, 8193].into_iter().cycle() {
        let (now, later) = rest.split_at(size.min(rest.len()));
        input.write_all(now).unwrap();
        rest = later;
        if rest.is_empty() {
            break;
        }
    }
    input.write_all(&[7]).unwrap();
    drop(input);
    assert!(reader.join().unwrap() == want);
    assert!(child.wait().unwrap().success());
}
