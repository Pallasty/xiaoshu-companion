//! C13 regression checks, including a false acceptance on longer sequences.
use xdm_grove::diagnostics::{fit_set, Contrast, Cut, Probe};
use xdm_grove::graph::{Error, Example, Graph, Result, Source};
use xdm_grove::growth::relay::{graft, Mode, Relay};
use xdm_grove::growth::{search_buds, Network, Retention, Task};

fn task(op: u8) -> Result<Task> {
    Task::all()
        .find(|t| t.delay() == 3 && t.op() == op)
        .ok_or(Error::Invariant)
}

#[test]
fn fits_have_equal_ticks_and_disjoint_calibration() -> Result<()> {
    let t = task(0)?;
    for mixed in [false, true] {
        let fit = fit_set(t, mixed);
        assert_eq!(fit.iter().map(|e| e.ticks).sum::<usize>(), 256);
        assert!(fit
            .iter()
            .all(|e| e.ticks == 4 || (mixed && e.ticks == 6 && matches!(e.bits >> 4, 0 | 3))));
        assert!(fit.iter().all(|e| e.label == t.label(e.bits & 15)));
    }
    Ok(())
}
#[test]
fn state_is_causal_and_delayed_cut_is_isolated() -> Result<()> {
    let mut g = Graph::default();
    let a = g.add(0.)?;
    let b = g.add(0.)?;
    g.connect(a, Source::Input, 1.)?;
    g.connect(b, Source::Previous(a), 1.)?;
    let row = Example {
        bits: 2,
        ticks: 2,
        label: false,
    };
    assert_eq!(g.states(row, 1)?, g.states(Example { bits: 3, ..row }, 1)?);
    assert_eq!(g.states(row, 0), Err(Error::InvalidData));
    assert_eq!(g.states(row, 3), Err(Error::InvalidData));
    let saved = g.clone();
    let mut cut = g.silenced(&[(b, a)])?;
    assert_eq!(cut.output(row, b)?, 0.);
    assert!(g.output(row, b)? > 0.);
    assert_eq!(cut.fit(b, &[row], 1), Err(Error::Frozen));
    assert_eq!(g.silenced(&[(a, b)]), Err(Error::InvalidNode));
    assert!(saved.identical(&g));
    Ok(())
}
#[test]
fn flip_counts_use_each_pair_once() -> Result<()> {
    let target = "0000000011111111";
    let long = target.repeat(16);
    let c = Contrast::measure(target, &long, &long)?;
    assert_eq!(
        c,
        Contrast {
            required: 128,
            ..Contrast::default()
        }
    );
    let other = "0".repeat(128) + &"1".repeat(128);
    let c = Contrast::measure(target, &other, &long)?;
    assert_eq!((c.missed, c.groups, c.shifted), (128, 16, 128));
    assert_eq!(Contrast::measure(target, &long, &other)?.spurious, 128);
    assert!(Contrast::measure("wrong", &long, &long).is_err());
    Ok(())
}
#[test]
fn fixed_relay_transports_previous_bits_and_needs_delay() -> Result<()> {
    let t = task(2)?;
    let bank = Relay::new(41, Mode::Fixed)?;
    let (m, _, cost) = bank.train(&t.rows(4), &fit_set(t, false))?;
    let test = t.rows(8);
    assert_eq!(cost.synapse_ticks, 2949120);
    let p = Probe::select(&m, &t.rows(5), 1, 3)?.ok_or(Error::Invariant)?;
    assert_eq!(p.errors(&m, &test)?, 0);
    assert_eq!(m.score(&test)?.wrong, 0);
    let cut = Cut::select(&m, &t.rows(5))?;
    assert_eq!(cut.all.score(&test)?.wrong, 128);
    assert_eq!(cut.single.score(&test)?.wrong, 128);
    assert!(Probe::select(&m, &t.rows(5), 4, 3).is_err());
    Ok(())
}
#[test]
fn teacher_is_shared_without_writing_back() -> Result<()> {
    let relay = Relay::new(43, Mode::Taught)?;
    assert_eq!(relay.teacher_visits, 40960);
    let baseline = relay.attach(&task(0)?.rows(4))?;
    for op in [0, 2, 4] {
        let t = task(op)?;
        let (net, _, _) = relay.train(&t.rows(4), &fit_set(t, true))?;
        for row in t.rows(8) {
            for id in 0..3 {
                assert_eq!(
                    net.graph.output(row, id)?.to_bits(),
                    baseline.graph.output(row, id)?.to_bits()
                );
            }
        }
    }
    assert!(relay
        .attach(&task(0)?.rows(4))?
        .graph
        .identical(&baseline.graph));
    Ok(())
}
#[test]
fn wiring_control_and_novelty_spend_equal_training_visits() -> Result<()> {
    let t = task(3)?;
    let base = Network::start(&t.rows(4))?;
    let fit = fit_set(t, true);
    for method in [Retention::Wire, Retention::Novel, Retention::Chain] {
        let (net, path, cost) = search_buds(&base, &fit, 41, 3, method)?;
        assert_eq!((cost.candidates, cost.synapse_ticks), (48, 9338880));
        assert!(net.unchanged_old(&base, &t.rows(8))?);
        if method == Retention::Chain {
            assert_eq!(path, "0233");
            assert_eq!(net.score(&t.rows(8))?.wrong, 0);
        }
    }
    Ok(())
}
#[test]
fn graft_can_correct_readout_without_changing_source() -> Result<()> {
    let t = task(0)?;
    let base = Network::start(&t.rows(4))?;
    let fit = fit_set(t, true);
    let (parent, _, _) = search_buds(&base, &fit, 42, 3, Retention::Novel)?;
    let saved = parent.clone();
    let test = t.rows(8);
    let p = Probe::select(&parent, &fit, 1, 3)?.ok_or(Error::Invariant)?;
    assert_eq!(p.errors(&parent, &test)?, 0);
    assert_eq!(parent.score(&test)?.wrong, 28);
    let (child, _, _) = graft(&parent, p.node, 42, &t.rows(4), &fit)?;
    assert_eq!(child.score(&test)?.wrong, 0);
    assert!(parent.graph.identical(&saved.graph));
    for row in test {
        assert_eq!(
            child.graph.output(row, parent.head)?,
            parent.graph.output(row, parent.head)?
        );
    }
    Ok(())
}
#[test]
fn double_calibration_does_not_certify_all_lengths() -> Result<()> {
    let t = task(4)?;
    let start = t.rows(4);
    let base = Network::start(&start)?;
    let fit = fit_set(t, true);
    let (parent, _, _) = search_buds(&base, &fit, 43, 3, Retention::Novel)?;
    let p = Probe::select(&parent, &fit, 1, 3)?.ok_or(Error::Invariant)?;
    let (child, _, _) = graft(&parent, p.node, 43, &start, &fit)?;
    let extra: Vec<_> = (16..48).map(|x| t.case(x, 6)).collect();
    assert!(child.accept(&base, &t.rows(5))?);
    assert!(child.accept(&base, &extra)?);
    assert_eq!(child.score(&t.rows(8))?.wrong, 23);
    Ok(())
}
