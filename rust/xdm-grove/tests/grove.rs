use xdm_grove::graph::{Error, Example, Graph, Result, Source};
use xdm_grove::growth::{buds, controls, grow, Network, Task};
use xdm_grove::inquiry::{Parent, Slot, AUDIT, QUESTIONS, SUPPORT};

fn task(d: u8, op: u8) -> Result<Task> {
    Task::all()
        .find(|t| t.delay() == d && t.op() == op)
        .ok_or(Error::InvalidData)
}
#[test]
fn cycle_is_atomic_and_delay_is_legal() -> Result<()> {
    let mut g = Graph::default();
    let h = g.add(0.)?;
    let a = g.add(0.)?;
    g.connect(h, Source::Now(a), 1.)?;
    g.connect(a, Source::Input, 1.)?;
    let old = g.clone();
    assert_eq!(g.connect(a, Source::Now(h), 1.), Err(Error::Cycle));
    assert_eq!(g.connect(a, Source::Now(a), 1.), Err(Error::Cycle));
    assert_eq!(g.connect(h, Source::Now(a), 1.), Err(Error::Duplicate));
    assert!(old.identical(&g));
    g.connect(a, Source::Previous(h), 1.)?;
    let x = Example {
        bits: 1,
        ticks: 1,
        label: true,
    };
    assert_eq!(g.output(x, h)?, 1_f64.tanh().tanh());
    Ok(())
}
#[test]
fn sequence_reset_and_adam_continuation() -> Result<()> {
    let mut g = Graph::default();
    let a = g.add(0.)?;
    g.connect(a, Source::Previous(a), 0.9)?;
    g.connect(a, Source::Input, 0.7)?;
    let rows = task(1, 2)?.rows(4);
    let before = g.output(rows[1], a)?;
    g.output(rows[15], a)?;
    assert_eq!(g.output(rows[1], a)?, before);
    let mut copy = g.clone();
    g.fit(a, &rows, 10)?;
    copy.fit(a, &rows, 4)?;
    let mut child = copy.clone();
    child.fit(a, &rows, 6)?;
    assert!(child.identical(&g));
    assert!(!copy.identical(&child));
    Ok(())
}
#[test]
fn capacity_and_malformed_rows_fail_closed() -> Result<()> {
    let mut g = Graph::default();
    assert_eq!(g.add(f64::NAN), Err(Error::InvalidData));
    for _ in 0..64 {
        g.add(0.)?;
    }
    assert_eq!(g.add(0.), Err(Error::Capacity));
    for i in 0..4 {
        for j in 0..64 {
            g.connect(i, Source::Previous(j), 0.)?;
        }
    }
    assert_eq!(g.connect(5, Source::Input, 0.), Err(Error::Capacity));
    let prev = g.clone();
    let row = Example {
        ticks: 1,
        bits: 2,
        label: false,
    };
    assert_eq!(g.fit(0, &[row], 1), Err(Error::InvalidData));
    assert_eq!(g.fit(0, &[], 1), Err(Error::InvalidData));
    assert_eq!(
        g.output(Example { ticks: 9, ..row }, 0),
        Err(Error::InvalidData)
    );
    assert!(prev.identical(&g));
    Ok(())
}
#[test]
fn prune_sweeps_disconnected_delayed_cycles_and_keeps_frozen_roots() -> Result<()> {
    let mut g = Graph::default();
    let old = g.add(0.)?;
    g.freeze();
    let h = g.add(0.)?;
    let b = g.add(0.)?;
    assert_eq!(g.connect(old, Source::Input, 0.), Err(Error::Frozen));
    g.connect(b, Source::Previous(b), 1.)?;
    g.connect(h, Source::Now(b), 0.)?;
    g.prune(h, Source::Now(b), &[h])?;
    assert_eq!(g.size(), (2, 0));
    assert_eq!(g.connect(h, Source::Now(b), 1.), Err(Error::InvalidNode));
    assert_ne!(g.add(0.)?, b);
    Ok(())
}
#[test]
fn calibration_can_reject_a_perfect_fit() -> Result<()> {
    let t = task(3, 2)?;
    let fit = t.rows(4);
    let base = Network::start(&fit)?;
    let parent = base.clone();
    let candidates = controls(&base, &fit, 41)?;
    let (_, dense, _) = candidates
        .iter()
        .find(|(s, _, _)| *s == "dense")
        .ok_or(Error::Invariant)?;
    assert_eq!(dense.score(&fit)?.wrong, 0);
    assert!(!dense.accept(&base, &t.rows(5))?);
    assert!(base.graph.identical(&parent.graph));
    Ok(())
}
#[test]
fn search_does_not_modify_parent_and_trim_keeps_behavior() -> Result<()> {
    let t = task(3, 0)?;
    let fit = t.rows(4);
    let base = Network::start(&fit)?;
    let before = base.clone();
    let result = grow(&base, &fit, 42)?;
    assert_eq!(result.cost.candidates, 9);
    assert_eq!(result.best.routes(), "333");
    let small = result.best.trim(&fit)?;
    assert!(small.graph.size().0 < result.best.graph.size().0);
    assert!(small.accept(&base, &t.rows(5))?);
    assert!(small.unchanged_old(&base, &t.rows(8))?);
    assert_eq!(small.score(&t.rows(8))?.wrong, 0);
    assert!(before.graph.identical(&base.graph));
    Ok(())
}
#[test]
fn one_cell_per_round_equal_budget() -> Result<()> {
    let fit = task(3, 3)?.rows(4);
    let base = Network::start(&fit)?;
    for width in [1, 3] {
        let (candidate, wire, budget) = buds(&base, &fit, 41, width)?;
        assert_eq!(budget.candidates, 48);
        assert_eq!(budget.rows, 61440);
        assert_eq!(budget.synapse_ticks, 2334720);
        assert_eq!(wire.len() + 2, candidate.graph.size().0);
        assert!(wire
            .bytes()
            .enumerate()
            .all(|(i, b)| usize::from(b - b'0') <= i + 2));
    }
    Ok(())
}
#[test]
fn support_only_selection_and_retraction() -> Result<()> {
    let t = task(1, 0)?;
    let parent = Parent::new(SUPPORT.map(|x| t.case(x, 4)).to_vec(), 41)?;
    assert!(AUDIT
        .iter()
        .all(|x| !SUPPORT.contains(x) && !QUESTIONS.contains(x)));
    assert!(parent.learn(&[t.case(AUDIT[0], 4)]).is_err());
    let x = t.case(1, 4);
    let mut slot = Slot::new(x);
    let other = Slot::new(x);
    let c = slot.train(&parent)?;
    assert!(slot.current(&c).is_ok());
    assert!(matches!(other.current(&c), Err(Error::Stale)));
    slot.revise(x.label);
    assert!(matches!(slot.current(&c), Err(Error::Stale)));
    let fresh = slot.train(&parent)?;
    assert!(slot
        .current(&fresh)?
        .graph
        .identical(&parent.learn(&[x])?.graph));
    Ok(())
}
#[test]
fn complementary_examples_can_help_only_together() -> Result<()> {
    let t = task(1, 0)?;
    let parent = Parent::new(SUPPORT.map(|x| t.case(x, 4)).to_vec(), 41)?;
    let test = t.rows(8);
    let a = t.case(1, 4);
    let b = t.case(10, 4);
    for extra in [&[][..], &[a], &[b]] {
        assert_eq!(parent.learn(extra)?.score(&test)?.wrong, 64);
    }
    assert_eq!(parent.learn(&[a, b])?.score(&test)?.wrong, 0);
    Ok(())
}
