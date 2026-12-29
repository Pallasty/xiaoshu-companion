//! Diagnostic only: FIT-selected recurrent taps and second calibration gate.
#![forbid(unsafe_code)]
use xdm_grove::diagnostics::{fit_set, Probe};
use xdm_grove::graph::{Error, Result};
use xdm_grove::growth::relay::graft;
use xdm_grove::growth::{search_buds, Network, Retention, Task};

fn run(t: Task, seed: u64) -> Result<()> {
    let start = t.rows(4);
    let base = Network::start(&start)?;
    let fit = fit_set(t, true);
    let (parent, wire, _) = search_buds(&base, &fit, seed, 3, Retention::Novel)?;
    let p = Probe::select(&parent, &fit, 1, 3)?.ok_or(Error::Invariant)?;
    let cal = t.rows(5);
    let extra: Vec<_> = (16..48).map(|x| t.case(x, 6)).collect();
    let test = t.rows(8);
    for (name, src) in [
        ("original", None),
        ("last", Some(parent.old)),
        ("first", Some(2)),
        ("probe", Some(p.node)),
    ] {
        let (net, cost) = if let Some(src) = src {
            let (net, _, cost) = graft(&parent, src, seed, &start, &fit)?;
            (net, cost.synapse_ticks)
        } else {
            (parent.clone(), 0)
        };
        let accept = net.accept(&base, &cal)?;
        let strict = accept && net.accept(&base, &extra)?;
        for &row in &test {
            let before = parent.graph.states(row, row.ticks)?;
            let after = net.graph.states(row, row.ticks)?;
            for (id, v) in before {
                if !after
                    .iter()
                    .any(|(j, x)| *j == id && x.to_bits() == v.to_bits())
                {
                    return Err(Error::Invariant);
                }
            }
        }
        let selected = if accept { &net } else { &base };
        let safe = if strict { &net } else { &base };
        let actions = net.actions(&test)?;
        let (changes, cut_wrong, removed) = if let Some(source) = src {
            let edges: Vec<_> = net
                .graph
                .delays()
                .into_iter()
                .filter(|&(dst, s)| s == source && dst > net.head)
                .collect();
            if edges.len() != 2 {
                return Err(Error::Invariant);
            }
            let mut cut = net.clone();
            cut.graph = net.graph.silenced(&edges)?;
            let cut_actions = cut.actions(&test)?;
            (
                actions
                    .bytes()
                    .zip(cut_actions.bytes())
                    .filter(|(a, b)| a != b)
                    .count(),
                cut.score(&test)?.wrong,
                cut_actions,
            )
        } else {
            (0, net.score(&test)?.wrong, actions.clone())
        };
        println!("graft\t{}\t{seed}\t{name}\t{wire}\t{}\t{cost}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{changes}\t{cut_wrong}\t{actions}\t{removed}",t.op(),src.map_or(-1,|i|i as i32),p.errors(&parent,&fit)?,p.errors(&parent,&test)?,net.score(&cal)?.wrong,net.score(&extra)?.wrong,u8::from(accept),u8::from(strict),net.score(&test)?.wrong,selected.score(&test)?.wrong,safe.score(&test)?.wrong);
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("protocol\te51531cf9e5f76fe3cb55a7e1c08f20320d29530aa206be85c2d7ea0efd25cb7");
    for seed in 41..=43 {
        for t in Task::all().filter(|t| t.delay() == 3) {
            run(t, seed)?;
        }
    }
    Ok(())
}
