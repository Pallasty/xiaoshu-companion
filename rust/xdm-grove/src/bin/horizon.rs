//! Reproduce the fixed short-lag growth, source selection and admission study.
#![forbid(unsafe_code)]
use xdm_grove::diagnostics::{fit_set, Probe};
use xdm_grove::graph::{Error, Result, Sequence};
use xdm_grove::growth::relay::graft;
use xdm_grove::growth::{search_buds, Network, Retention, Task};
use xdm_grove::horizon::{majority, select_nine, state, stress};

fn predict(net: &Network, r: Sequence) -> Result<bool> {
    Ok(state(net, r, r.ticks, net.head)? >= 0.)
}
fn pack(actions: &[bool]) -> String {
    actions
        .chunks_exact(4)
        .map(|chunk| {
            let value = chunk.iter().fold(0usize, |v, &b| v * 2 + usize::from(b));
            b"0123456789abcdef"[value] as char
        })
        .collect()
}
fn gate(pass: bool, wrong: usize, fallback: usize) -> String {
    let (coverage, errors, abstain) = if pass { (768, wrong, 0) } else { (0, 0, 768) };
    let rollback = if pass { wrong } else { fallback };
    format!(
        "{coverage},{errors},{rollback},{},{},{},{}",
        errors * 2 + abstain,
        errors * 6 + abstain,
        rollback * 2,
        rollback * 6
    )
}
fn run(t: Task, seed: u64, policy: Retention) -> Result<()> {
    let start = t.rows(4);
    let base = Network::start(&start)?;
    let fit = fit_set(t, true);
    let (parent, wire, cost) = search_buds(&base, &fit, seed, 3, policy)?;
    if cost.synapse_ticks != 9_338_880 || cost.candidates != 48 {
        return Err(Error::Invariant);
    }
    let p = Probe::select(&parent, &fit, 1, 3)?.ok_or(Error::Invariant)?;
    let nine = select_nine(&parent)?;
    let mut cal = t.rows(5);
    cal.extend((16..48).map(|x| t.case(x, 6)));
    for (name, probe) in [("original", p), ("fit", p), ("nine", nine)] {
        let (net, extra) = if name == "original" {
            (parent.clone(), 0)
        } else {
            let (net, _, cost) = graft(&parent, probe.node, seed, &start, &fit)?;
            (net, cost.synapse_ticks)
        };
        let table = majority(&parent, probe, &fit)?;
        let short = net.score(&cal)?.wrong;
        let mut long = 0;
        for bits in 0..1024 {
            let row = Sequence {
                bits,
                ticks: 10,
                label: false,
            };
            long += usize::from(predict(&net, row)? != t.label(bits as u8));
        }
        let mut fallback = 0;
        let mut source = 0;
        let mut missed = 0;
        let mut discrete = 0;
        let mut drift = 0.;
        let mut wrong = [0; 3];
        let mut actions = Vec::new();
        let mut decoded = Vec::new();
        let mut signs = Vec::new();
        for (i, ticks) in [16, 32, 64].into_iter().enumerate() {
            for r in stress(ticks)? {
                let y = t.label(r.bits as u8);
                let b = predict(&net, r)?;
                let v = state(&parent, r, ticks - 1, probe.node)?;
                let d = (v >= 0.) ^ probe.invert;
                let ok = d == (r.bits & 8 != 0);
                let sign = table[2 * usize::from(d) + (r.bits & 1) as usize];
                let reference =
                    state(&parent, start[(r.bits & 15) as usize].into(), 3, probe.node)?;
                drift += (v.abs() - reference.abs()).abs();
                source += usize::from(!ok);
                discrete += usize::from(sign != y);
                missed += usize::from(ok && b != y);
                fallback += usize::from(predict(&base, r)? != y);
                wrong[i] += usize::from(b != y);
                let old = state(&net, r, ticks, net.old)?;
                if old.to_bits() != state(&base, r, ticks, base.old)?.to_bits()
                    || (old >= 0.) != (r.bits & 1 != 0)
                {
                    return Err(Error::Invariant);
                }
                actions.push(b);
                decoded.push(d);
                signs.push(sign);
            }
        }
        let total = wrong.iter().sum();
        let op = t.op();
        let node = probe.node;
        let inv = u8::from(probe.invert);
        let fit_err = net.score(&fit)?.wrong;
        let [e16, e32, e64] = wrong;
        let mean = drift / 768.;
        let a = gate(short == 0, total, fallback);
        let b = gate(short + long == 0, total, fallback);
        println!("{policy:?}\t{op}\t{seed}\t{wire}\t{name}\t{node}\t{inv}\t{extra}\t{fit_err}\t{short}\t{long}\t{e16}\t{e32}\t{e64}\t{source}\t{missed}\t{discrete}\t{mean:.9}\t{fallback}\t{a}\t{b}\t{}\t{}\t{}",pack(&actions),pack(&decoded),pack(&signs));
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("protocol\ta312e7335af3fb6aa1a8bca01b0aaf66a3f4ef5ce4218fa047c67a4706b82867");
    println!("policy\top\tseed\twire\tmode\tnode\tinvert\textra\tfit\tcal\tcal10\te16\te32\te64\tsource\tmissed\tdiscrete\tdrift\tfallback\tshort\tlong\tactions\tdecoded\tsigns");
    for policy in [
        Retention::Wire,
        Retention::Novel,
        Retention::Chain,
        Retention::Random,
        Retention::General,
        Retention::Stages,
    ] {
        for seed in 41..=43 {
            for t in Task::all().filter(|t| t.delay() == 3) {
                run(t, seed, policy)?;
            }
        }
    }
    Ok(())
}
