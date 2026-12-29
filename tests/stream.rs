use micro_voice_isolation::{Micro, Network, Settings};

const RATES: [u32; 6] = [8000, 16000, 24000, 32000, 44100, 48000];

const DELAYS: [u32; 4] = [48, 32, 16, 1];

fn delayed(width: usize, rate: u32, delay_ms: u32) -> Micro {
    let path = format!("{}/weights/micro-{width}.nfw", env!("CARGO_MANIFEST_DIR"));
    let network = Network::from_bytes(&std::fs::read(path).unwrap()).unwrap();
    let settings = Settings {
        delay_ms,
        ..Settings::for_width(width)
    };
    Micro::new(rate, network, settings).unwrap()
}

fn signal(n: usize) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let x = i as f32;
            (12000. * (0.08 * x).cos() + 6500. * (0.154 * x).sin()) as i16
        })
        .collect()
}

fn run(filter: &mut Micro, input: &[i16], packet: usize) -> Vec<i16> {
    let (mut out, mut fed) = (Vec::new(), 0);
    for chunk in input.chunks(packet) {
        filter.process(chunk, |x| out.extend_from_slice(x));
        fed += chunk.len();
        assert_eq!(fed, out.len() + filter.pending());
        assert!(filter.pending() < filter.delay_samples());
    }
    filter.finish(|x| out.extend_from_slice(x));
    assert_eq!(out.len(), input.len());
    out
}

#[test]
fn packet_size_never_changes_the_sound() {
    for (width, delay) in [(32, 48), (64, 48), (128, 48), (128, 32), (128, 16), (128, 1)] {
        for rate in RATES {
            let mut f = delayed(width, rate, delay);
            let input = signal(rate as usize + 1);
            let whole = run(&mut f, &input, input.len());
            for packet in [rate as usize / 50, rate as usize / 10, 333] {
                assert!(
                    run(&mut f, &input, packet) == whole,
                    "{width} units, {rate} Hz, {delay} ms, {packet}"
                );
            }
        }
    }
}

#[test]
fn delay_is_as_asked() {
    for rate in [8000, 16000, 24000, 32000, 48000] {
        for delay in DELAYS {
            let f = delayed(64, rate, delay);
            assert_eq!(f.delay_samples() * 1000, (delay * rate) as usize);
        }
    }
}

#[test]
fn silence_and_short_inputs() {
    for width in [32, 64, 128] {
        for delay in DELAYS {
            let mut f = delayed(width, 16000, delay);
            assert!(run(&mut f, &[0; 16000], 320).iter().all(|&v| v == 0));
            for n in [0, 1, 255, 256, 257, 511, 512, 513] {
                run(&mut f, &signal(n), 100);
            }
        }
    }
}

#[test]
fn unsupported_rate_is_an_error() {
    let path = format!("{}/weights/micro-32.nfw", env!("CARGO_MANIFEST_DIR"));
    let network = Network::from_bytes(&std::fs::read(path).unwrap()).unwrap();
    assert!(Micro::new(22050, network, Settings::for_width(32)).is_err());
}

#[test]
fn unusable_settings_are_errors() {
    let path = format!("{}/weights/micro-32.nfw", env!("CARGO_MANIFEST_DIR"));
    let network = Network::from_bytes(&std::fs::read(path).unwrap()).unwrap();
    let good = Settings::for_width(32);
    for settings in [
        Settings { mask: f32::NAN, ..good },
        Settings { mask: 1.5, ..good },
        Settings { release: 2., ..good },
        Settings { low: 0.6, ..good },
        Settings { delay_ms: 0, ..good },
        Settings { delay_ms: 49, ..good },
    ] {
        assert!(Micro::new(16000, network.clone(), settings).is_err());
    }
}

/// `run` checks after every packet that fewer samples than the delay are missing. One sample at a time shows every moment.
#[test]
fn nothing_waits_longer_than_the_delay() {
    for delay in DELAYS {
        let mut f = delayed(64, 16000, delay);
        let input = signal(8000);
        assert_eq!(run(&mut f, &input, 1).len(), input.len());
    }
}
