//! Micro: a streaming filter for mono PCM16 calls. It keeps the nearest speaker and silences other people.
//!
//! ```no_run
//! use micro_voice_isolation::{Micro, Network, Settings};
//!
//! let network = Network::from_bytes(&std::fs::read("weights/micro-64.nfw").unwrap()).unwrap();
//! let settings = Settings::for_width(network.width());
//! let mut filter = Micro::new(16_000, network, settings).unwrap(); // one per microphone
//! let mut out = Vec::new();
//! filter.process(&[0i16; 320], |samples| out.extend_from_slice(samples));
//! filter.finish(|samples| out.extend_from_slice(samples));
//! assert_eq!(out.len(), 320);
//! ```
#![forbid(unsafe_code)]

#[cfg(target_endian = "big")]
compile_error!("Micro uses little-endian packed weights and PCM samples.");

mod estimator;
mod filter;
mod math;
mod spectrum;

pub use estimator::Network;
pub use filter::{Micro, Settings};
