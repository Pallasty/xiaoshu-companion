//! Post-hoc single-cell control, no prebuilt delay chain.
#![forbid(unsafe_code)]
use xdm_grove::graph::{Error, Result};
use xdm_grove::growth::{buds, Network, Task};
fn main() -> Result<()> {
    println!("protocol\t003f57f49fa4a8fb7f6db22174207f8f752ab86ab46fc3fe0d1be68cac872406");
    for task in Task::all() {
        let fit = task.rows(4);
        let cal = task.rows(5);
        let test = task.rows(8);
        let base = Network::start(&fit)?;
        for seed in 41..=43 {
            for width in [1, 3] {
                let (candidate, wire, cost) = buds(&base, &fit, seed, width)?;
                let pass = candidate.accept(&base, &cal)?;
                if !candidate.unchanged_old(&base, &test)? {
                    return Err(Error::Invariant);
                }
                let selected = if pass { &candidate } else { &base };
                println!(
                    "bud\t{}\t{}\t{seed}\t{width}\t{wire}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    task.delay(),
                    task.op(),
                    cost.candidates,
                    cost.rows,
                    cost.synapse_ticks,
                    candidate.score(&fit)?.wrong,
                    candidate.score(&cal)?.wrong,
                    u8::from(pass),
                    candidate.score(&test)?.wrong,
                    selected.score(&test)?.wrong,
                    candidate.actions(&test)?
                );
            }
        }
    }
    Ok(())
}
