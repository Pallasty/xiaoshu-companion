use std::collections::BTreeSet;
use xdm_grove::archive::Archive;
use xdm_grove::diagnostics::{fit_set, Probe};
use xdm_grove::graph::{Error, Example, Graph, Result, Sequence, Source};
use xdm_grove::growth::{search_buds, Network, Retention, Task};
use xdm_grove::horizon::{select_nine, stress};

#[test]
fn sequence_boundaries_reject_before_mutation() -> Result<()> {
    let mut g = Graph::default();
    let n = g.add(0.)?;
    g.connect(n, Source::Input, 1.)?;
    let before = g.clone();
    let good = Sequence {
        bits: 1 << 63,
        ticks: 64,
        label: true,
    };
    for ticks in [0, 1, 63, 65, usize::MAX] {
        let bad = Sequence { ticks, ..good };
        assert_eq!(g.fit_sequences(n, &[good, bad], 1), Err(Error::InvalidData));
        assert_eq!(g.sequence_states(bad, 1), Err(Error::InvalidData));
    }
    assert!(before.identical(&g));
    assert!(g.sequence_states(good, 1)?[0].1 > 0.);
    assert!(g.sequence_states(good, 64)?[0].1 < 0.);
    assert_eq!(g.sequence_states(good, 65), Err(Error::InvalidData));
    assert_eq!(
        g.output(
            Example {
                bits: 0,
                ticks: 9,
                label: true
            },
            n
        ),
        Err(Error::InvalidData)
    );
    Ok(())
}
#[test]
fn short_and_long_examples_agree_bitwise() -> Result<()> {
    let mut a = Graph::default();
    let h = a.add(0.1)?;
    a.connect(h, Source::Input, 0.3)?;
    a.connect(h, Source::Previous(h), -0.4)?;
    let mut b = a.clone();
    let task = Task::all().next().ok_or(Error::Invariant)?;
    let rows = fit_set(task, true);
    a.fit(h, &rows, 30)?;
    b.fit_sequences(
        h,
        &rows.iter().copied().map(Sequence::from).collect::<Vec<_>>(),
        30,
    )?;
    assert!(a.identical(&b));
    for row in task.rows(8) {
        assert_eq!(
            a.output(row, h)?.to_bits(),
            b.sequence_states(row.into(), 8)?[0].1.to_bits()
        );
    }
    Ok(())
}
#[test]
fn stress_pairs_balance_every_tail() -> Result<()> {
    for ticks in [16, 32, 64] {
        let cases = stress(ticks)?;
        assert_eq!(
            cases.iter().map(|r| r.bits).collect::<BTreeSet<_>>().len(),
            256
        );
        for (i, r) in cases.iter().enumerate() {
            assert_eq!(r.ticks, ticks);
            assert_eq!(r.bits & 15, (i & 15) as u64);
            assert_eq!(cases[i ^ 8].bits, r.bits ^ 8);
        }
    }
    assert!(stress(8).is_err());
    Ok(())
}
#[test]
fn independent_pool_changes_a_novel_tap() -> Result<()> {
    let t = Task::all()
        .find(|t| t.delay() == 3 && t.op() == 2)
        .ok_or(Error::Invariant)?;
    let fit = fit_set(t, true);
    let base = Network::start(&t.rows(4))?;
    let (net, _, cost) = search_buds(&base, &fit, 41, 3, Retention::Novel)?;
    assert_eq!(cost.synapse_ticks, 9_338_880);
    let probe = Probe::select(&net, &fit, 1, 3)?.ok_or(Error::Invariant)?;
    assert_eq!((probe.node, select_nine(&net)?.node), (3, 4));
    Ok(())
}
#[test]
fn correction_invalidates_only_affected_prefixes() -> Result<()> {
    let mut a = Archive::train(41, Some(16))?;
    let b = Archive::train(41, Some(16))?;
    let row = Sequence {
        ticks: 64,
        bits: 1 << 16,
        label: false,
    };
    let handles = (0..=32).map(|i| a.issue(i)).collect::<Result<Vec<_>>>()?;
    assert!(a.identical(&b));
    assert_eq!(a.correct(&b.issue(16)?), Err(Error::Stale));
    assert_eq!(a.correct(&handles[15]), Err(Error::InvalidData));
    assert!(a.identical(&b));
    assert!(a.read(&handles[16], row)? < 0.);
    a.correct(&handles[16])?;
    assert!(a.read(&a.issue(16)?, row)? > 0.);
    for (depth, h) in handles.iter().enumerate() {
        if depth < 16 {
            assert_eq!(a.read(h, row)?, b.read(&b.issue(depth)?, row)?);
        } else {
            assert_eq!(a.read(h, row), Err(Error::Stale));
        }
    }
    assert_eq!(a.correct(&handles[16]), Err(Error::Stale));
    assert!(a.identical(&Archive::train(41, None)?));
    Ok(())
}
#[test]
fn missing_history_is_not_a_negative_label() -> Result<()> {
    let bank = Archive::train(42, None)?;
    let h = bank.issue(32)?;
    let row = Sequence {
        ticks: 32,
        bits: 0,
        label: false,
    };
    assert_eq!(bank.read(&h, row), Err(Error::InvalidData));
    assert!(bank.read(&h, Sequence { ticks: 33, ..row })? < 0.);
    assert!(
        bank.read(
            &h,
            Sequence {
                ticks: 33,
                bits: 1 << 32,
                ..row
            }
        )? > 0.
    );
    assert!(bank.issue(33).is_err());
    Ok(())
}
