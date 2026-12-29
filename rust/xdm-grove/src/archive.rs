//! In-process, immutable prefix snapshots. Handles are capabilities scoped to one
//! checkpoint allocation, never content hashes or user-supplied generation IDs.
use crate::graph::{Error, Graph, Result, Sequence, Source};
use crate::horizon::noise;
use std::rc::Rc;

const MAX: usize = 32;
#[derive(Clone)]
pub struct Handle {
    depth: usize,
    identity: Rc<()>,
}
struct Snapshot {
    graph: Graph,
    identity: Rc<()>,
}
pub struct Archive {
    seed: u64,
    checkpoints: Vec<Snapshot>,
    inverted: Option<usize>,
}

pub fn support(seed: u64) -> Vec<u64> {
    (0..8)
        .flat_map(|i| {
            let x = noise(seed.wrapping_mul(1000).wrapping_add(i));
            [x, !x]
        })
        .collect()
}

impl Archive {
    pub fn train(seed: u64, inverted: Option<usize>) -> Result<Self> {
        if inverted.is_some_and(|i| i > MAX) {
            return Err(Error::InvalidData);
        }
        let checkpoints = Self::grow(Graph::default(), seed, 0, inverted)?;
        Ok(Self {
            seed,
            checkpoints,
            inverted,
        })
    }
    fn grow(
        mut graph: Graph,
        seed: u64,
        start: usize,
        inverted: Option<usize>,
    ) -> Result<Vec<Snapshot>> {
        let words = support(seed);
        let mut out = Vec::new();
        for depth in start..=MAX {
            let node = graph.add(0.)?;
            if node != depth {
                return Err(Error::Invariant);
            }
            graph.connect(
                node,
                if depth == 0 {
                    Source::Input
                } else {
                    Source::Previous(depth - 1)
                },
                0.,
            )?;
            let rows: Vec<_> = words
                .iter()
                .map(|&bits| Sequence {
                    bits,
                    ticks: 64,
                    label: (bits & (1 << depth) != 0) ^ (Some(depth) == inverted),
                })
                .collect();
            graph.fit_sequences(node, &rows, 40)?;
            graph.freeze();
            out.push(Snapshot {
                graph: graph.clone(),
                identity: Rc::new(()),
            });
        }
        Ok(out)
    }
    pub fn issue(&self, depth: usize) -> Result<Handle> {
        let s = self.checkpoints.get(depth).ok_or(Error::InvalidNode)?;
        Ok(Handle {
            depth,
            identity: s.identity.clone(),
        })
    }
    fn resolve(&self, handle: &Handle) -> Result<&Graph> {
        self.checkpoints
            .get(handle.depth)
            .filter(|s| Rc::ptr_eq(&s.identity, &handle.identity))
            .map(|s| &s.graph)
            .ok_or(Error::Stale)
    }
    pub fn read(&self, handle: &Handle, row: Sequence) -> Result<f64> {
        let graph = self.resolve(handle)?;
        if row.ticks <= handle.depth {
            return Err(Error::InvalidData);
        }
        graph
            .sequence_states(row, row.ticks)?
            .into_iter()
            .find(|(id, _)| *id == handle.depth)
            .map(|(_, v)| v)
            .ok_or(Error::Invariant)
    }
    pub fn identical(&self, other: &Self) -> bool {
        self.seed == other.seed
            && self.inverted == other.inverted
            && self.checkpoints.len() == other.checkpoints.len()
            && self
                .checkpoints
                .iter()
                .zip(&other.checkpoints)
                .all(|(a, b)| a.graph.identical(&b.graph))
    }
    /// Only the designated wrong lesson can be replaced. Stage all descendants before publication.
    pub fn correct(&mut self, handle: &Handle) -> Result<()> {
        self.resolve(handle)?;
        let depth = handle.depth;
        if self.inverted != Some(depth) {
            return Err(Error::InvalidData);
        }
        let prefix = if depth == 0 {
            Graph::default()
        } else {
            self.checkpoints[depth - 1].graph.clone()
        };
        let rebuilt = Self::grow(prefix, self.seed, depth, None)?;
        self.checkpoints.truncate(depth);
        self.checkpoints.extend(rebuilt);
        self.inverted = None;
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn snapshot_for_test(&self, depth: usize) -> Result<Graph> {
        Ok(self.resolve(&self.issue(depth)?)?.clone())
    }
    /// Diagnostic copy only: a cut is not a legal correction or a new archive.
    pub fn cut_snapshot(&self, handle: &Handle, edge: usize) -> Result<Graph> {
        let graph = self.resolve(handle)?;
        if !(1..=MAX).contains(&edge) {
            return Err(Error::InvalidNode);
        }
        if handle.depth < edge {
            Ok(graph.clone())
        } else {
            graph.silenced(&[(edge, edge - 1)])
        }
    }
}
