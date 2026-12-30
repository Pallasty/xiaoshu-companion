//! Transfer two stages of memory across tasks without sharing mutable model state.
use super::{choose, Cost, Network, Rng};
use crate::graph::{Error, Example, Graph, Node, Result, Source};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Random,
    Joint,
    Fixed,
    Taught,
}

pub struct Relay {
    prefix: Graph,
    old: Node,
    stages: [Node; 2],
    mode: Mode,
    seed: u64,
    pub teacher_visits: usize,
}

fn copy_rows(delay: usize) -> Vec<Example> {
    (0..16)
        .map(|bits| Example {
            bits,
            ticks: 4,
            label: bits & (1 << delay) != 0,
        })
        .collect()
}
impl Relay {
    pub fn new(seed: u64, mode: Mode) -> Result<Self> {
        let mut prefix = Graph::default();
        let old = prefix.add(0.)?;
        prefix.connect(old, Source::Input, 0.2)?;
        prefix.fit(old, &copy_rows(0), 80)?;
        prefix.freeze();
        let mut rng = Rng(seed.wrapping_add(10000));
        let mut src = old;
        let mut stages = [0; 2];
        let mut teacher_visits = 0;
        for (idx, stage) in stages.iter_mut().enumerate() {
            let (b, current, previous) = if mode == Mode::Fixed {
                (0., 0., 1.)
            } else {
                (0.5 * rng.draw(), rng.draw(), rng.draw())
            };
            let id = prefix.add(b)?;
            prefix.connect(id, Source::Input, current)?;
            prefix.connect(id, Source::Previous(src), previous)?;
            if mode == Mode::Taught {
                prefix.fit(id, &copy_rows(idx + 1), 80)?;
                teacher_visits += prefix.size().1 * 64 * 80;
            }
            prefix.freeze();
            *stage = id;
            src = id;
        }
        Ok(Self {
            prefix,
            old,
            stages,
            mode,
            seed,
            teacher_visits,
        })
    }
    pub fn attach(&self, start: &[Example]) -> Result<Network> {
        let mut graph = self.prefix.clone();
        let head = graph.add(0.)?;
        graph.connect(head, Source::Input, 0.2)?;
        graph.fit(head, start, 40)?;
        if self.mode == Mode::Joint {
            for id in self.stages {
                graph.release(id)?;
            }
        }
        Ok(Network {
            graph,
            old: self.old,
            head,
            paths: Vec::new(),
        })
    }
    pub fn train(&self, start: &[Example], fit: &[Example]) -> Result<(Network, String, Cost)> {
        let base = self.attach(start)?;
        readout(&base, self.stages[1], None, self.seed, fit)
    }
}

/// Reuse a prior network as a frozen feature graph, retaining its recurrent readout.
pub fn graft(
    parent: &Network,
    source: Node,
    seed: u64,
    start: &[Example],
    fit: &[Example],
) -> Result<(Network, String, Cost)> {
    graft_sources(parent, source, None, seed, start, fit)
}

/// A second independent source adds two weights, not another hidden unit.
pub fn graft_sources(
    parent: &Network,
    source: Node,
    second: Option<Node>,
    seed: u64,
    start: &[Example],
    fit: &[Example],
) -> Result<(Network, String, Cost)> {
    let mut base = parent.clone();
    base.graph.freeze();
    base.head = base.graph.add(0.)?;
    if source >= base.head || second.is_some_and(|i| i >= base.head) {
        return Err(Error::InvalidNode);
    }
    base.graph.connect(base.head, Source::Input, 0.2)?;
    base.graph.fit(base.head, start, 40)?;
    readout(&base, source, second, seed, fit)
}

fn readout(
    base: &Network,
    source: Node,
    second: Option<Node>,
    seed: u64,
    fit: &[Example],
) -> Result<(Network, String, Cost)> {
    let mut best = None;
    let mut cost = Cost::default();
    let mut selected = 0;
    for k in 0..12 {
        let mut rng = Rng(seed.wrapping_add(100 * k));
        let mut extra = Rng(seed.wrapping_add(100 * k + 77));
        let mut model = base.clone();
        for _ in 0..2 {
            let cell = model.graph.add(0.5 * rng.draw())?;
            model.graph.connect(cell, Source::Input, rng.draw())?;
            model
                .graph
                .connect(cell, Source::Previous(source), rng.draw())?;
            if let Some(i) = second {
                model
                    .graph
                    .connect(cell, Source::Previous(i), extra.draw())?;
            }
            model.graph.connect(model.head, Source::Now(cell), 0.)?;
        }
        let candidate = base.train_child(model, fit, &mut cost)?;
        let previous = best.as_ref().map(|(score, _)| *score);
        choose(&mut best, candidate, fit)?;
        if let Some((score, _)) = &best {
            if previous.map_or(true, |s| score.compare(&s).is_lt()) {
                selected = k;
            }
        }
    }
    Ok((
        best.ok_or(Error::Invariant)?.1,
        format!("init{selected}"),
        cost,
    ))
}
