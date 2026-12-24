//! micro WEIGHTS [rate=16000] [mask=0.95]: mono little-endian PCM16 on stdin and stdout.
use micro_voice_isolation::{Micro, Network, Settings};
use std::io::{Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: micro WEIGHTS [rate=16000] [mask=0.95] <in.pcm >out.pcm")?;
    let network = Network::from_bytes(&std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?)?;
    let (mut rate, mut settings) = (16_000, Settings::for_width(network.width()));
    for arg in args {
        match arg.split_once('=') {
            Some(("rate", v)) => rate = v.parse()?,
            Some(("mask", v)) => settings.mask = v.parse()?,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    let mut filter = Micro::new(rate, network, settings)?;
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout().lock());
    let mut result = Ok(());
    let mut send = |samples: &[i16]| {
        if result.is_ok() {
            // Flushed every time, so a live listener never waits for a full buffer.
            result = output
                .write_all(bytemuck::cast_slice(samples))
                .and_then(|()| output.flush());
        }
    };
    // A read may end in the middle of a sample. Keep the odd byte for the next one.
    let (mut bytes, mut held) = ([0u8; 8192], 0);
    loop {
        let n = held + input.read(&mut bytes[held..])?;
        if n == held {
            break;
        }
        let samples: Vec<i16> = bytes[..n]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        filter.process(&samples, &mut send);
        held = n % 2;
        bytes[0] = bytes[n - 1];
    }
    filter.finish(&mut send);
    Ok(result?)
}
