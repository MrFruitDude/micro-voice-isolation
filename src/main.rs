//! micro WEIGHTS [rate=16000] [mask=0.95] [delay=48]: mono little-endian PCM16 on stdin and stdout.
use micro_voice_isolation::{Micro, Network, Settings};
use std::fs::File;
use std::io::{Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(all(unix, target_arch = "x86_64", not(target_feature = "avx2")))]
    hand_over();
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: micro WEIGHTS [rate=16000] [mask=0.95] [delay=48] <in.pcm >out.pcm")?;
    let network = Network::from_bytes(&std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?)?;
    let (mut rate, mut settings) = (16_000, Settings::for_width(network.width()));
    for arg in args {
        match arg.split_once('=') {
            Some(("rate", v)) => rate = v.parse()?,
            Some(("mask", v)) => settings.mask = v.parse()?,
            Some(("delay", v)) => settings.delay_ms = v.parse()?,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    let mut filter = Micro::new(rate, network, settings)?;
    let (mut input, mut output) = (std::io::stdin().lock(), stdout()?);
    // A read may end in the middle of a sample. Keep the odd byte for the next one.
    let (mut samples, mut held) = ([0i16; 4096], 0);
    let mut ready = Vec::with_capacity(2 * samples.len());
    loop {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut samples);
        let n = held + input.read(&mut bytes[held..])?;
        if n == held {
            break;
        }
        filter.process(&samples[..n / 2], |x| ready.extend_from_slice(x));
        // One write for everything a read made ready, so a live listener waits for nothing and wakes once.
        output.write_all(bytemuck::cast_slice(&ready))?;
        ready.clear();
        held = n % 2;
        if held == 1 {
            samples[0] = samples[n / 2];
        }
    }
    filter.finish(|x| ready.extend_from_slice(x));
    Ok(output.write_all(bytemuck::cast_slice(&ready))?)
}

/// The Linux download holds this program twice. On a processor from about 2015 on, `micro-v3` takes over: the same code
/// built for it, about a quarter cheaper per live call. The process, its pipes and its arguments stay the same.
#[cfg(all(unix, target_arch = "x86_64", not(target_feature = "avx2")))]
fn hand_over() {
    use std::arch::is_x86_feature_detected as has;
    use std::os::unix::process::CommandExt;
    let modern = has!("avx2") && has!("bmi1") && has!("bmi2") && has!("f16c") && has!("fma") && has!("lzcnt");
    if modern
        && has!("movbe")
        && let Ok(me) = std::env::current_exe()
    {
        // Returns only if there is no such file. Then this build does the work.
        let _ = std::process::Command::new(me.with_file_name("micro-v3"))
            .args(std::env::args_os().skip(1))
            .exec();
    }
}

/// Standard output without Rust's line buffer, which splits the audio after any byte that looks like a line end.
fn stdout() -> std::io::Result<File> {
    #[cfg(unix)]
    let handle = std::os::fd::AsFd::as_fd(&std::io::stdout()).try_clone_to_owned()?;
    #[cfg(windows)]
    let handle = std::os::windows::io::AsHandle::as_handle(&std::io::stdout()).try_clone_to_owned()?;
    Ok(handle.into())
}
