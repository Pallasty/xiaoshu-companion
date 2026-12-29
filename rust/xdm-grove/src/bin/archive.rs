//! Paired interventions on explicit delay lines, not learned wiring.
#![forbid(unsafe_code)]
use std::collections::BTreeSet;
use xdm_grove::archive::{support, Archive};
use xdm_grove::graph::{Error, Result, Sequence};
use xdm_grove::growth::Task;
use xdm_grove::horizon::noise;

fn run(seed: u64) -> Result<()> {
    let clean = Archive::train(seed, None)?;
    let mut library = Archive::train(seed, Some(16))?;
    let h8 = library.issue(8)?;
    let h16 = library.issue(16)?;
    let h32 = library.issue(32)?;
    let sample = Sequence {
        bits: 0,
        ticks: 64,
        label: false,
    };
    if clean.read(&h8, sample) != Err(Error::Stale) {
        return Err(Error::Invariant);
    }
    for mode in ["clean", "inverted", "cut", "repaired"] {
        if mode == "repaired" {
            library.correct(&h16)?;
            if !library.identical(&clean)
                || library.read(&h16, sample) != Err(Error::Stale)
                || library.read(&h32, sample) != Err(Error::Stale)
                || library.read(&h8, sample)?.to_bits()
                    != clean.read(&clean.issue(8)?, sample)?.to_bits()
            {
                return Err(Error::Invariant);
            }
        }
        let bank = if matches!(mode, "clean" | "cut") {
            &clean
        } else {
            &library
        };
        for depth in [8, 16, 32] {
            let h = bank.issue(depth)?;
            let cut = bank.cut_snapshot(&h, 16)?;
            let mut seen: BTreeSet<_> = support(seed).into_iter().collect();
            let mut wrong = 0;
            let mut pairs = 0;
            let mut failures = [0; 5];
            let mut margin = f64::INFINITY;
            for i in 0..256 {
                let x = noise(seed * 100_000 + i);
                let mut last = false;
                for bits in [x, x ^ (1 << depth)] {
                    if !seen.insert(bits) {
                        return Err(Error::Invariant);
                    }
                    let row = Sequence {
                        bits,
                        ticks: 64,
                        label: false,
                    };
                    let v = if mode == "cut" {
                        cut.sequence_states(row, 64)?
                            .into_iter()
                            .find(|(n, _)| *n == depth)
                            .ok_or(Error::Invariant)?
                            .1
                    } else {
                        bank.read(&h, row)?
                    };
                    if mode == "repaired"
                        && v.to_bits() != clean.read(&clean.issue(depth)?, row)?.to_bits()
                    {
                        return Err(Error::Invariant);
                    }
                    let memory = v >= 0.;
                    margin = margin.min(v.abs());
                    let truth = bits & (1 << depth) != 0;
                    wrong += usize::from(memory != truth);
                    if bits != x {
                        pairs += usize::from(last != memory);
                    }
                    last = memory;
                    for t in Task::all().filter(|t| t.delay() == 3) {
                        let label = |a: bool| t.label((u8::from(a) << 3) | (bits & 1) as u8);
                        failures[t.op() as usize] += usize::from(label(memory) != label(truth));
                    }
                }
            }
            let [a, b, c, d, e] = failures;
            println!(
                "{seed}\t{mode}\t{depth}\t{wrong}\t{pairs}\t{margin:.12e}\t{a}\t{b}\t{c}\t{d}\t{e}"
            );
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("protocol\ta312e7335af3fb6aa1a8bca01b0aaf66a3f4ef5ce4218fa047c67a4706b82867");
    println!("seed\tmode\tdepth\twrong\tflips\tmin_abs\tand\tor\txor\ta_not_b\tb_not_a");
    for seed in 41..=43 {
        run(seed)?;
    }
    Ok(())
}
