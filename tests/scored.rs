//! The published scores belong to exact outputs. This compares every build with what the scored filters wrote.
use micro_voice_isolation::{Micro, Network, Settings};

fn pcm(name: &str) -> Vec<i16> {
    let bytes = std::fs::read(format!("{}/tests/data/{name}.pcm", env!("CARGO_MANIFEST_DIR"))).unwrap();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect()
}

#[test]
fn output_matches_the_scored_filters() {
    let call = pcm("call");
    for width in [32, 64, 128] {
        let path = format!("{}/weights/micro-{width}.nfw", env!("CARGO_MANIFEST_DIR"));
        let network = Network::from_bytes(&std::fs::read(path).unwrap()).unwrap();
        let mut filter = Micro::new(16_000, network, Settings::for_width(width)).unwrap();
        let mut out = Vec::new();
        for packet in call.chunks(1600) {
            filter.process(packet, |x| out.extend_from_slice(x));
        }
        filter.finish(|x| out.extend_from_slice(x));
        let want = pcm(&format!("micro-{width}"));
        assert_eq!(out.len(), want.len());
        // Processors round differently. Compiler settings alone moved samples by up to 10 steps of 32,768.
        let steps = |(a, b): (&i16, &i16)| (i32::from(*a) - i32::from(*b)).abs();
        let worst = out.iter().zip(&want).map(steps).max().unwrap();
        let moved = out.iter().zip(&want).filter(|&(a, b)| a != b).count();
        println!(
            "micro-{width}: largest difference {worst}, {moved} of {} samples differ",
            want.len()
        );
        assert!(
            worst <= 32 && moved * 20 <= want.len(),
            "micro-{width} no longer sounds like the scored filter"
        );
    }
}
