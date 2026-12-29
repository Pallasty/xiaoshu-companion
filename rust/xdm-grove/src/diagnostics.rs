//! Select a sign probe and a cut on calibration sequences only.
use crate::graph::{Error, Example, Node, Result};
use crate::growth::{Network, Task};

#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub node: Node,
    pub invert: bool,
    pub before: usize,
    pub lag: usize,
}
impl Probe {
    pub fn decode(self, model: &Network, row: Example) -> Result<bool> {
        let tick = row
            .ticks
            .checked_sub(self.before)
            .ok_or(Error::InvalidData)?;
        let (_, x) = model
            .graph
            .states(row, tick)?
            .into_iter()
            .find(|(i, _)| *i == self.node)
            .ok_or(Error::InvalidNode)?;
        Ok((x >= 0.) ^ self.invert)
    }
    pub fn errors(self, model: &Network, rows: &[Example]) -> Result<usize> {
        let mut count = 0;
        for &r in rows {
            if self.lag >= r.ticks || self.lag >= u8::BITS as usize || self.before > self.lag {
                return Err(Error::InvalidData);
            }
            count += usize::from(self.decode(model, r)? != (r.bits & (1 << self.lag) != 0));
        }
        Ok(count)
    }
    pub fn select(
        model: &Network,
        rows: &[Example],
        before: usize,
        lag: usize,
    ) -> Result<Option<Self>> {
        let row = *rows.first().ok_or(Error::InvalidData)?;
        let mut best = None;
        for (node, _) in model.graph.states(row, row.ticks)? {
            if node == model.old || node == model.head {
                continue;
            }
            for invert in [false, true] {
                let p = Self {
                    node,
                    invert,
                    before,
                    lag,
                };
                let rank = (p.errors(model, rows)?, node, invert);
                if best.as_ref().map_or(true, |(score, _)| rank < *score) {
                    best = Some((rank, p));
                }
            }
        }
        Ok(best.map(|(_, p)| p))
    }
}

pub struct Cut {
    pub edge: Option<(Node, Node)>,
    pub single: Network,
    pub all: Network,
}
impl Cut {
    pub fn select(model: &Network, cal: &[Example]) -> Result<Self> {
        let edges = model.graph.delays();
        let mut all = model.clone();
        all.graph = model.graph.silenced(&edges)?;
        let mut best = None;
        for &edge in &edges {
            let mut net = model.clone();
            net.graph = model.graph.silenced(&[edge])?;
            let wrong = net.score(cal)?.wrong;
            if best.as_ref().map_or(true, |(n, _, _)| wrong > *n) {
                best = Some((wrong, edge, net));
            }
        }
        let (edge, single) = match best {
            Some((_, edge, net)) => (Some(edge), net),
            None => (None, all.clone()),
        };
        Ok(Self { edge, single, all })
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Contrast {
    pub groups: usize,
    pub shifted: usize,
    pub missed: usize,
    pub spurious: usize,
    pub required: usize,
}
impl Contrast {
    /// Inputs must be in increasing bit order. Each unordered flip pair is counted once.
    pub fn measure(short: &str, long: &str, truth: &str) -> Result<Self> {
        if short.len() != 16
            || long.len() != 256
            || truth.len() != 256
            || ![short, long, truth]
                .iter()
                .all(|s| s.bytes().all(|b| matches!(b, b'0' | b'1')))
        {
            return Err(Error::InvalidData);
        }
        let mut result = Self::default();
        let y = truth.as_bytes();
        let out = long.as_bytes();
        for (i, &b) in short.as_bytes().iter().enumerate() {
            result.groups += usize::from((1..16).any(|k| out[i + 16 * k] != out[i]));
            result.shifted += (0..16).filter(|k| out[i + 16 * k] != b).count();
        }
        for i in 0..256 {
            if i & 8 == 0 {
                let required = y[i] != y[i + 8];
                let changed = out[i] != out[i + 8];
                result.required += usize::from(required);
                result.missed += usize::from(required && !changed);
                result.spurious += usize::from(!required && changed);
            }
        }
        Ok(result)
    }
}

/// Two support regimes with equal sums of time steps.
pub fn fit_set(t: Task, mixed: bool) -> Vec<Example> {
    let mut rows = t.rows(4);
    if mixed {
        for prefix in [0, 48] {
            rows.extend((0..16).map(|i| t.case(prefix + i, 6)));
        }
    } else {
        for _ in 0..3 {
            rows.extend(t.rows(4));
        }
    }
    rows
}
