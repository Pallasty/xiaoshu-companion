//! Deterministic TSV report. Run with --release; no external input.
#![forbid(unsafe_code)]
use xdm_grove::graph::{Error, Example, Result};
use xdm_grove::growth::{controls, grow, Network, Task};
use xdm_grove::inquiry::{recovery, Parent, QUESTIONS, SUPPORT};

fn exact(fit: &[Example], rows: &[Example]) -> String {
    let rules: Vec<_> = Task::all()
        .filter(|t| fit.iter().all(|r| r.label == t.label(r.bits)))
        .collect();
    rows.iter()
        .map(|r| match rules.first() {
            Some(t) if rules.iter().all(|q| q.label(r.bits) == t.label(r.bits)) => {
                if t.label(r.bits) {
                    '1'
                } else {
                    '0'
                }
            }
            _ => '?',
        })
        .collect()
}
fn compare(task: Task, seed: u64) -> Result<()> {
    let id = format!("{}\t{}\t{}", task.delay(), task.op(), seed);
    let fit = task.rows(4);
    let cal = task.rows(5);
    let test = task.rows(8);
    let base = Network::start(&fit)?;
    let search = grow(&base, &fit, seed)?;
    let mut methods = controls(&base, &fit, seed)?;
    let trimmed = search.best.trim(&fit)?;
    methods.push(("grow", search.best, search.cost.clone()));
    methods.push(("trim", trimmed, search.cost));
    for (path, score) in search.rounds {
        println!("round\t{id}\t{path}\t{}\t{:.12}", score.wrong, score.loss);
    }
    let mut frozen = Vec::new();
    for (name, model, cost) in methods {
        let accept = model.accept(&base, &cal)?;
        frozen.push((name, model, cost, accept));
    }
    for (name, model, cost, accept) in frozen {
        if !model.unchanged_old(&base, &test)? {
            return Err(Error::Invariant);
        }
        let selected = if accept { &model } else { &base };
        let (nodes, links) = model.graph.size();
        println!(
            "model\t{id}\t{name}\t{}\t{nodes}\t{links}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            model.routes(),
            cost.candidates,
            cost.rows,
            cost.synapse_ticks,
            model.score(&fit)?.wrong,
            model.score(&cal)?.wrong,
            u8::from(accept),
            model.score(&test)?.wrong,
            selected.score(&test)?.wrong,
            model.actions(&test)?
        );
    }
    println!("exact\t{id}\t{}", exact(&fit, &test));
    Ok(())
}
fn inquire(task: Task, seed: u64) -> Result<()> {
    let id = format!("{}\t{}\t{}", task.delay(), task.op(), seed);
    let parent = Parent::new(SUPPORT.into_iter().map(|x| task.case(x, 4)).collect(), seed)?;
    let start = parent.learn(&[])?;
    let choice = parent.choose(&start)?;
    let test = task.rows(8);
    let baseline = start.actions(&test)?;
    println!(
        "query\t{id}\t{}\t{}\t{}\t{}\t{}",
        choice.compatible,
        choice.simulations,
        QUESTIONS[choice.disagreement],
        choice.pick.map_or(-1, |i| i32::from(QUESTIONS[i])),
        baseline
    );
    let mut cases = vec![];
    for (i, &x) in QUESTIONS.iter().enumerate() {
        cases.push((x, None));
        for &y in &QUESTIONS[i + 1..] {
            cases.push((x, Some(y)));
        }
    }
    for (x, second) in cases {
        let mut rows = vec![task.case(x, 4)];
        if let Some(y) = second {
            rows.push(task.case(y, 4));
        }
        let net = parent.learn(&rows)?;
        if x == QUESTIONS[0] && second.is_none() {
            println!(
                "recover\t{id}\t{}",
                recovery(&parent, rows[0], &net, &test)?
            );
        }
        let after = net.actions(&test)?;
        let (mut gained, mut lost) = (0, 0);
        for ((a, b), row) in baseline.chars().zip(after.chars()).zip(&test) {
            if a != b {
                if (b == '1') == row.label {
                    gained += 1
                } else {
                    lost += 1
                }
            }
        }
        println!(
            "outcome\t{id}\t{x}\t{}\t{gained}\t{lost}\t{}\t{after}",
            second.map_or(-1, i32::from),
            net.score(&test)?.wrong
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("protocol\t3f2bade122713b66326a0ff8030c378f142d450126df176ebffaa97bc41d45e5");
    for task in Task::all() {
        for seed in 41..=43 {
            compare(task, seed)?;
            inquire(task, seed)?;
        }
    }
    Ok(())
}
