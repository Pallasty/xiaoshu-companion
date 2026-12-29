//! C13: support, calibration and final evaluation are disjoint phases per model.
#![forbid(unsafe_code)]
use xdm_grove::diagnostics::{Contrast, Cut, Probe};
use xdm_grove::graph::{Error, Example, Result};
use xdm_grove::growth::relay::{Mode, Relay};
use xdm_grove::growth::{search_buds, Cost, Network, Retention, Task};

use xdm_grove::diagnostics::fit_set;
fn targets(rows: &[Example]) -> String {
    rows.iter()
        .map(|e| if e.label { '1' } else { '0' })
        .collect()
}
fn exact(rows: &[Example], test: &[Example]) -> Result<()> {
    let compatible: Vec<_> = Task::all()
        .filter(|t| rows.iter().all(|r| t.label(r.bits) == r.label))
        .collect();
    if compatible.is_empty()
        || !test
            .iter()
            .all(|r| compatible.iter().all(|t| t.label(r.bits) == r.label))
    {
        return Err(Error::Invariant);
    }
    Ok(())
}
fn changed(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).filter(|(x, y)| x != y).count()
}
struct Trial<'a> {
    task: Task,
    seed: u64,
    mixed: bool,
    base: &'a Network,
    fit: &'a [Example],
}
impl Trial<'_> {
    fn report(&self, method: &str, (net, wire, cost): (Network, String, Cost)) -> Result<()> {
        let cal = self.task.rows(5);
        let accept = net.accept(self.base, &cal)?;
        let cut = Cut::select(&net, &cal)?;
        let probes =
            [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3)].map(|(b, l)| Probe::select(&net, &cal, b, l));
        let short = self.task.rows(4);
        let mid = self.task.rows(7);
        let test = self.task.rows(8);
        if !net.unchanged_old(self.base, &test)? || !net.unchanged_old(self.base, &mid)? {
            return Err(Error::Invariant);
        }
        let selected = if accept { &net } else { self.base };
        let id = format!(
            "{}\t{}\t{}\t{}",
            self.task.op(),
            self.seed,
            if self.mixed { "mixed" } else { "fixed" },
            method
        );
        let s = net.actions(&short)?;
        let y = net.actions(&test)?;
        let m = net.actions(&mid)?;
        let truth = targets(&test);
        let c = Contrast::measure(&s, &y, &truth)?;
        let one = cut.single.actions(&test)?;
        let all = cut.all.actions(&test)?;
        let edge = cut.edge.map_or("-".to_owned(), |(d, s)| format!("{s}>{d}"));
        let mut codes = vec![];
        for p in probes {
            if let Some(probe) = p? {
                let decoded = test
                    .iter()
                    .map(|r| {
                        probe
                            .decode(&net, *r)
                            .map(|bit| if bit { '1' } else { '0' })
                    })
                    .collect::<Result<String>>()?;
                codes.push(format!(
                    "{}:{}:{}:{}:{}",
                    probe.node,
                    u8::from(probe.invert),
                    probe.errors(&net, &cal)?,
                    probe.errors(&net, &test)?,
                    decoded
                ));
            } else {
                codes.push("-".to_owned());
            }
        }
        println!("model\t{id}\t{wire}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{edge}\t{}\t{}\t{}\t{}",cost.candidates,cost.synapse_ticks,net.score(self.fit)?.wrong,net.score(&cal)?.wrong,u8::from(accept),changed(&m,&targets(&mid)),changed(&y,&truth),selected.score(&test)?.wrong,c.groups,c.shifted,c.required,c.missed,c.spurious,cut.single.score(&cal)?.wrong,cut.all.score(&cal)?.wrong,changed(&one,&y),changed(&one,&truth),changed(&all,&y),changed(&all,&truth));
        println!("probe\t{id}\t{}", codes.join("\t"));
        println!("trace\t{id}\t{s}\t{m}\t{y}\t{one}\t{all}");
        Ok(())
    }
}
fn main() -> Result<()> {
    println!("protocol\t6717131bb873fb7ab268c8f3d4444ee53d1930e1bddc29fc424c1a7c5b3a8269");
    for seed in 41..=43 {
        let mut bank = vec![];
        for mode in [Mode::Random, Mode::Joint, Mode::Fixed, Mode::Taught] {
            let relay = Relay::new(seed, mode)?;
            println!("bank\t{seed}\t{mode:?}\t{}", relay.teacher_visits);
            bank.push((mode, relay));
        }
        for task in Task::all().filter(|t| t.delay() == 3) {
            let start = task.rows(4);
            let base = Network::start(&start)?;
            for mixed in [false, true] {
                let fit = fit_set(task, mixed);
                exact(&fit, &task.rows(8))?;
                let trial = Trial {
                    task,
                    seed,
                    mixed,
                    base: &base,
                    fit: &fit,
                };
                for policy in [Retention::Wire, Retention::Novel, Retention::Chain] {
                    trial.report(
                        &format!("{policy:?}"),
                        search_buds(&base, &fit, seed, 3, policy)?,
                    )?;
                }
                for (mode, relay) in &bank {
                    trial.report(&format!("{mode:?}"), relay.train(&start, &fit)?)?;
                }
            }
        }
    }
    Ok(())
}
