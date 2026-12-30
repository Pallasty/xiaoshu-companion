//! All taps chosen before either the length-13 gate or final lengths.
#![forbid(unsafe_code)]
use xdm_grove::diagnostics::{fit_set, Probe};
use xdm_grove::graph::{Error, Node, Result, Sequence};
use xdm_grove::growth::relay::graft_sources;
use xdm_grove::growth::{search_buds, Network, Retention, Task};
use xdm_grove::horizon::{majority, rank_nine, state};
use xdm_grove::taps::{pool, Threshold};

enum Reader {
    Sign([bool; 4], bool),
    Cut(Threshold),
    Net(Network),
}
impl Reader {
    fn predict(&self, r: Sequence, x: f64) -> Result<bool> {
        let b = r.bits & 1 != 0;
        Ok(match self {
            Self::Sign(table, invert) => {
                table[2 * usize::from((x >= 0.) ^ invert) + usize::from(b)]
            }
            Self::Cut(c) => c.predict(x, b),
            Self::Net(n) => state(n, r, r.ticks, n.head)? >= 0.,
        })
    }
}
struct Arm {
    name: &'static str,
    src: Node,
    second: Option<Node>,
    reader: Reader,
    extra: usize,
}
fn run(t: Task, seed: u64, policy: Retention) -> Result<()> {
    let fit = fit_set(t, true);
    let start = t.rows(4);
    let base = Network::start(&start)?;
    let (parent, wire, _) = search_buds(&base, &fit, seed, 3, policy)?;
    let f = Probe::select(&parent, &fit, 1, 3)?.ok_or(Error::Invariant)?;
    let ranked = rank_nine(&parent)?;
    let p = *ranked.first().ok_or(Error::Invariant)?;
    let second = ranked.get(1).ok_or(Error::Invariant)?.node;
    let auto = Threshold::select(&parent, &fit, t)?;
    let mut arms = Vec::new();
    for (name, src, second) in [
        ("fit", f.node, None),
        ("nine", p.node, None),
        ("pair", p.node, Some(second)),
        ("auto_net", auto.node, None),
    ] {
        let (net, _, c) = graft_sources(&parent, src, second, seed, &start, &fit)?;
        arms.push(Arm {
            name,
            src,
            second,
            reader: Reader::Net(net),
            extra: c.synapse_ticks,
        });
    }
    for (name, src, reader) in [
        (
            "sign",
            p.node,
            Reader::Sign(majority(&parent, p, &fit)?, p.invert),
        ),
        (
            "threshold",
            p.node,
            Reader::Cut(Threshold::fit(&parent, p.node, &fit)?),
        ),
        ("auto_cut", auto.node, Reader::Cut(auto)),
    ] {
        arms.push(Arm {
            name,
            src,
            reader,
            second: None,
            extra: 0,
        });
    }
    for arm in arms {
        let mut errors = [0; 4];
        let mut drift = 0.;
        let mut hex = String::new();
        let mut nibble = 0;
        for (i, ticks) in [13, 17, 29, 53].into_iter().enumerate() {
            for (j, r) in pool(ticks)?.into_iter().enumerate() {
                let x = state(&parent, r, ticks - 1, arm.src)?;
                let b = arm.reader.predict(r, x)?;
                errors[i] += usize::from(b != t.label(r.bits as u8));
                if i > 0 {
                    let reference =
                        state(&parent, start[(r.bits & 15) as usize].into(), 3, arm.src)?;
                    drift += (x.abs() - reference.abs()).abs();
                }
                nibble = nibble * 2 + usize::from(b);
                if j % 4 == 3 {
                    hex.push(b"0123456789abcdef"[nibble] as char);
                    nibble = 0;
                }
            }
        }
        let [gate, a, b, c] = errors;
        println!(
            "{policy:?}\t{}\t{seed}\t{wire}\t{}\t{}\t{}\t{}\t{gate}\t{a}\t{b}\t{c}\t{:.9}\t{hex}",
            t.op(),
            arm.name,
            arm.src,
            arm.second.map_or(-1, |v| v as i32),
            arm.extra,
            drift / 1536.
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("protocol\te5ed9daad7d05d6426393a08d82b520b1cfc4d4ccf13b207effd3eb6213d9af4");
    println!(
        "policy\top\tseed\twire\tarm\tsrc\tsecond\textra\tgate\te17\te29\te53\tdrift\tactions"
    );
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
