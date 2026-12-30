use std::collections::BTreeSet;
use xdm_grove::branches::{
    affected, compare, truth, Evidence, Hold, Host, Init, Plan, Setup, COUNT, NAMES,
};
use xdm_grove::diagnostics::fit_set;
use xdm_grove::graph::{Error, Result, Sequence};
use xdm_grove::growth::relay::graft_sources;
use xdm_grove::growth::{search_buds, Network, Retention, Task};
use xdm_grove::horizon::rank_nine;
use xdm_grove::taps::{pool, Threshold};

fn setup(init: Init) -> Setup {
    Setup { seed: 41, init }
}
#[test]
fn teacher_only_edge_is_not_an_inference_wire() {
    let names = |teacher| {
        NAMES
            .chars()
            .zip(affected(teacher))
            .filter_map(|(c, b)| b.then_some(c))
            .collect::<String>()
    };
    assert_eq!(names(false), "BDGK");
    assert_eq!(names(true), "BDGHJKL");
}
#[test]
fn wiring_misses_h_and_local_patch_breaks_compensation() -> Result<()> {
    let cfg = setup(Init::Zero);
    let local = compare(cfg, Plan::Local)?;
    assert_eq!((local.gained, local.lost), (768, 1536));
    assert!(!local.same_as_clean);
    let wire = compare(cfg, Plan::Wire)?;
    assert!(!wire.same_as_clean);
    assert_eq!(wire.wrong, [0, 0, 0, 0, 0, 0, 0, 768, 0, 0, 0]);
    Ok(())
}
#[test]
fn zero_symmetry_saves_work_but_jitter_removes_saving() -> Result<()> {
    for init in [Init::Zero, Init::Jitter] {
        let cfg = setup(init);
        let exact = compare(cfg, Plan::Exact)?;
        let closure = compare(cfg, Plan::Closure)?;
        for run in [&exact, &closure] {
            assert!(run.same_as_clean);
            assert_eq!(run.wrong, [0; COUNT]);
            assert_eq!((run.gained, run.lost), (1536, 0));
        }
        if init == Init::Zero {
            assert_eq!(exact.cost.trained, "BDHJ");
            assert!(exact.cost.fit_visits + exact.cost.proof_visits < closure.cost.fit_visits);
        } else {
            assert_eq!(exact.cost.trained, closure.cost.trained);
            assert!(exact.cost.proof_visits > 0);
        }
    }
    Ok(())
}
#[test]
fn pause_survives_bad_evidence_and_never_revives_old_tickets() -> Result<()> {
    let mut host = Host::new(setup(Init::Zero))?;
    let row = Sequence {
        bits: 6,
        ticks: 5,
        label: false,
    };
    let tickets = (0..COUNT)
        .map(|i| host.issue(i)?.ok_or(Error::Invariant))
        .collect::<Result<Vec<_>>>()?;
    let lesson = std::array::from_fn(|i| i & 2 != 0);
    assert!(matches!(host.correct(&lesson), Err(Error::Stale)));
    host.pause(Hold::Conflict)?;
    assert_eq!(host.pause(Hold::Withdrawn), Err(Error::Stale));
    let mut bad = lesson;
    bad[31] = !bad[31];
    assert!(matches!(host.correct(&bad), Err(Error::InvalidData)));
    assert_eq!(host.evidence(), Evidence::Paused(Hold::Conflict));
    for (i, t) in tickets.iter().enumerate() {
        assert_eq!(host.issue(i)?.is_none(), affected(true)[i]);
        assert_eq!(host.read(t, row) == Err(Error::Stale), affected(true)[i]);
    }
    host.correct(&lesson)?;
    assert_eq!(host.evidence(), Evidence::Corrected);
    assert!(matches!(host.correct(&lesson), Err(Error::Stale)));
    for (i, t) in tickets.iter().enumerate() {
        assert_eq!(host.read(t, row) == Err(Error::Stale), affected(true)[i]);
        let now = host.issue(i)?.ok_or(Error::Invariant)?;
        assert_eq!(host.read(&now, row)?, truth(6)[i]);
    }
    Ok(())
}
#[test]
fn equal_graph_is_not_same_authority_or_enough_history() -> Result<()> {
    let a = Host::new(setup(Init::Zero))?;
    let mut b = Host::new(setup(Init::Zero))?;
    let ticket = a.issue(7)?.ok_or(Error::Invariant)?;
    let r = Sequence {
        bits: 0,
        ticks: 4,
        label: false,
    };
    assert_eq!(a.read(&ticket, r), Err(Error::InvalidData));
    assert_eq!(
        b.read(&ticket, Sequence { ticks: 5, ..r }),
        Err(Error::Stale)
    );
    b.pause(Hold::Withdrawn)?;
    assert!(b.issue(7)?.is_none());
    assert!(b.issue(COUNT).is_err());
    Ok(())
}
#[test]
fn all_selection_gate_and_test_pools_are_disjoint_and_balanced() -> Result<()> {
    let mut seen = BTreeSet::new();
    for n in [11, 13, 17, 29, 53] {
        let rows = pool(n)?;
        assert_eq!(rows.len(), if n < 17 { 256 } else { 512 });
        for (i, r) in rows.into_iter().enumerate() {
            assert_eq!(r.bits & 15, (i & 15) as u64);
            assert!(seen.insert((r.ticks, r.bits)));
            assert_eq!(r.bits >> n, 0);
        }
    }
    assert!(pool(64).is_err());
    Ok(())
}
#[test]
fn two_sources_extend_only_the_new_readout() -> Result<()> {
    let task = Task::all()
        .find(|t| t.delay() == 3 && t.op() == 1)
        .ok_or(Error::Invariant)?;
    let fit = fit_set(task, true);
    let start = task.rows(4);
    let base = Network::start(&start)?;
    let (parent, _, _) = search_buds(&base, &fit, 41, 3, Retention::Wire)?;
    let ranks = rank_nine(&parent)?;
    let a = ranks[0].node;
    let b = ranks[1].node;
    assert_ne!(a, b);
    let before = parent.graph.clone();
    assert!(matches!(
        graft_sources(&parent, a, Some(a), 41, &start, &fit),
        Err(Error::Duplicate)
    ));
    let (one, _, cost1) = graft_sources(&parent, a, None, 41, &start, &fit)?;
    let (both, _, cost2) = graft_sources(&parent, a, Some(b), 41, &start, &fit)?;
    assert_eq!(cost2.synapse_ticks - cost1.synapse_ticks, 2 * 256 * 80 * 12);
    assert_eq!(both.graph.size().1, one.graph.size().1 + 2);
    assert!(before.identical(&parent.graph));
    for row in task.rows(5) {
        let grown = both.graph.states(row, 5)?;
        for (id, x) in parent.graph.states(row, 5)? {
            let y = grown
                .iter()
                .find(|(i, _)| *i == id)
                .ok_or(Error::Invariant)?
                .1;
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
    assert!(Threshold::fit(&parent, a, &[]).is_err());
    Ok(())
}
