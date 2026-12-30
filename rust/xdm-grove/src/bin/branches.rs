//! Synthetic branch interventions and trusted-host availability audit.
#![forbid(unsafe_code)]
use xdm_grove::branches::{affected, compare, truth, Hold, Host, Init, Plan, Setup, COUNT};
use xdm_grove::graph::{Error, Result, Sequence};
fn audit(setup: Setup, reason: Hold) -> Result<()> {
    let mut host = Host::new(setup)?;
    let other = Host::new(setup)?;
    let mut tickets = Vec::new();
    for i in 0..COUNT {
        tickets.push(host.issue(i)?.ok_or(Error::Invariant)?);
    }
    let mut old = 0;
    let mut foreign = 0;
    let rows: Vec<_> = (0..32)
        .map(|bits| Sequence {
            bits,
            ticks: 5,
            label: false,
        })
        .collect();
    for &r in &rows {
        for (i, t) in tickets.iter().enumerate() {
            old += usize::from(host.read(t, r)? != truth(r.bits)[i]);
            foreign += usize::from(other.read(t, r) == Err(Error::Stale));
        }
    }
    host.pause(reason)?;
    let mut answered = 0;
    let mut wrong = 0;
    let mut stale = 0;
    for &r in &rows {
        for (i, t) in tickets.iter().enumerate() {
            if let Some(current) = host.issue(i)? {
                let y = host.read(&current, r)?;
                if affected(true)[i] || host.read(t, r)? != y {
                    return Err(Error::Invariant);
                }
                answered += 1;
                wrong += usize::from(y != truth(r.bits)[i]);
            } else {
                if !affected(true)[i] || host.read(t, r) != Err(Error::Stale) {
                    return Err(Error::Invariant);
                }
                stale += 1;
            }
        }
    }
    let lesson = std::array::from_fn(|i| i & 2 != 0);
    host.correct(&lesson)?;
    for &r in &rows {
        for (i, t) in tickets.iter().enumerate() {
            let fresh = host.issue(i)?.ok_or(Error::Invariant)?;
            if host.read(&fresh, r)? != truth(r.bits)[i]
                || (host.read(t, r) == Err(Error::Stale)) != affected(true)[i]
            {
                return Err(Error::Invariant);
            }
        }
    }
    if foreign != COUNT * 32 {
        return Err(Error::Invariant);
    }
    println!("host\t{:?}\t{}\t{reason:?}\t{old}\t{answered}\t{wrong}\t{stale}\t{foreign}\t{}\t{}\t{}\t{}",setup.init,setup.seed,old*2,old*6,stale+2*wrong,stale+6*wrong);
    Ok(())
}
fn main() -> Result<()> {
    println!("protocol\te5ed9daad7d05d6426393a08d82b520b1cfc4d4ccf13b207effd3eb6213d9af4");
    println!("#repair\tinit\tseed\tplan\ttrained\tparams\ttrain\tproof\tteacher\tidentical\tlost\tgained\tA\tB\tC\tD\tE\tF\tG\tH\tJ\tK\tL");
    println!("#host\tinit\tseed\thold\told_wrong\tanswered\twrong\tstale\tforeign\told2\told6\tpause2\tpause6");
    for init in [Init::Zero, Init::Jitter] {
        for seed in 41..=43 {
            let setup = Setup { seed, init };
            for plan in [
                Plan::Full,
                Plan::Local,
                Plan::Wire,
                Plan::Closure,
                Plan::Exact,
            ] {
                let result = compare(setup, plan)?;
                let c = result.cost;
                print!(
                    "repair\t{init:?}\t{seed}\t{plan:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    c.trained,
                    c.parameters,
                    c.fit_visits,
                    c.proof_visits,
                    c.teacher_visits,
                    u8::from(result.same_as_clean),
                    result.lost,
                    result.gained
                );
                for wrong in result.wrong {
                    print!("\t{wrong}");
                }
                println!();
            }
            for reason in [Hold::Withdrawn, Hold::Conflict] {
                audit(setup, reason)?;
            }
        }
    }
    Ok(())
}
