//! Stable cell slots, same-tick DAG and recurrent edges. Each example starts at rest.
use std::collections::VecDeque;

pub type Node = usize;
const CAP: usize = 64;
const EDGES: usize = 256;
const TICKS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Input,
    Now(Node),
    Previous(Node),
}

#[derive(Clone, Copy, Debug)]
pub struct Example {
    pub bits: u8,
    pub ticks: usize,
    pub label: bool,
}
/// A separate input type keeps the original 8-tick contract intact.
#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    pub bits: u64,
    pub ticks: usize,
    pub label: bool,
}
impl From<Example> for Sequence {
    fn from(e: Example) -> Self {
        Self {
            bits: e.bits.into(),
            ticks: e.ticks,
            label: e.label,
        }
    }
}
impl Example {
    fn valid(self) -> bool {
        self.ticks <= TICKS && Sequence::from(self).valid()
    }
}
impl Sequence {
    fn target(self) -> f64 {
        if self.label {
            1.
        } else {
            -1.
        }
    }
    fn input(self, t: usize) -> f64 {
        if self.bits & (1 << (self.ticks - t)) == 0 {
            -1.
        } else {
            1.
        }
    }
    fn valid(self) -> bool {
        (1..=64).contains(&self.ticks) && self.bits.leading_zeros() as usize >= 64 - self.ticks
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Weight {
    value: f64,
    m: f64,
    v: f64,
    age: u32,
    grad: f64,
}
impl Weight {
    fn new(value: f64) -> Self {
        Self {
            value,
            ..Self::default()
        }
    }
    fn step(&mut self, n: f64) {
        let g = self.grad / n;
        self.grad = 0.;
        self.age += 1;
        self.m = 0.9 * self.m + 0.1 * g;
        self.v = 0.999 * self.v + 0.001 * g * g;
        let t = self.age as i32;
        self.value -= 0.03 * (self.m / (1. - 0.9_f64.powi(t)))
            / ((self.v / (1. - 0.999_f64.powi(t))).sqrt() + 1e-8);
    }
}
#[derive(Clone, Debug, PartialEq)]
struct Cell {
    live: bool,
    frozen: bool,
    bias: Weight,
    links: Vec<(Source, Weight)>,
}

#[derive(Default, Clone, Debug, PartialEq)]
pub struct Graph {
    cells: Vec<Cell>,
    order: Vec<Node>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Capacity,
    InvalidNode,
    InvalidData,
    Frozen,
    Duplicate,
    Cycle,
    Stale,
    Invariant,
}
pub type Result<T> = std::result::Result<T, Error>;

type Trace = [[f64; CAP]];
fn signal(s: Source, trace: &Trace, t: usize, row: Sequence) -> f64 {
    match s {
        Source::Input => row.input(t),
        Source::Now(i) => trace[t][i],
        Source::Previous(i) => trace[t - 1][i],
    }
}
impl Graph {
    pub fn size(&self) -> (usize, usize) {
        (
            self.order.len(),
            self.cells.iter().map(|c| c.links.len()).sum(),
        )
    }
    fn check(&self, id: Node) -> Result<()> {
        if self.cells.get(id).is_some_and(|c| c.live) {
            Ok(())
        } else {
            Err(Error::InvalidNode)
        }
    }
    pub fn add(&mut self, bias: f64) -> Result<Node> {
        if !bias.is_finite() {
            return Err(Error::InvalidData);
        }
        let id = self.cells.len();
        if id >= CAP {
            return Err(Error::Capacity);
        }
        self.cells.push(Cell {
            bias: Weight::new(bias),
            live: true,
            frozen: false,
            links: Vec::new(),
        });
        self.order.push(id);
        Ok(id)
    }
    // Only for deterministic prefix replay of a feed-forward delay DAG.
    // IDs stay identical; the caller must certify the training dependencies.
    pub(crate) fn reuse_next(&mut self, prior: &Graph) -> Result<()> {
        let n = self.cells.len();
        prior.check(n)?;
        let cell = &prior.cells[n];
        if !cell.frozen
            || cell.links.iter().any(|(source, _)| match source {
                Source::Input => false,
                Source::Previous(i) => *i >= n || self.check(*i).is_err(),
                Source::Now(_) => true,
            })
        {
            return Err(Error::InvalidData);
        }
        if self.size().1 + cell.links.len() > EDGES {
            return Err(Error::Capacity);
        }
        self.cells.push(cell.clone());
        self.order.push(n);
        Ok(())
    }
    pub fn freeze(&mut self) {
        for c in &mut self.cells {
            c.frozen = true;
        }
    }
    // Used only to release a previously frozen, random relay in the joint control.
    pub(crate) fn release(&mut self, node: Node) -> Result<()> {
        self.check(node)?;
        self.cells[node].frozen = false;
        Ok(())
    }
    /// Return live IDs and state one or more ticks into this fresh sequence.
    pub fn states(&self, row: Example, tick: usize) -> Result<Vec<(Node, f64)>> {
        if !row.valid() || tick == 0 || tick > row.ticks {
            return Err(Error::InvalidData);
        }
        let mut trace = [[0.; CAP]; TICKS + 1];
        self.forward(row.into(), &mut trace);
        Ok(self.order.iter().map(|&i| (i, trace[tick][i])).collect())
    }
    pub fn sequence_states(&self, row: Sequence, tick: usize) -> Result<Vec<(Node, f64)>> {
        if !row.valid() || tick == 0 || tick > row.ticks {
            return Err(Error::InvalidData);
        }
        let mut trace = vec![[0.; CAP]; row.ticks + 1];
        self.forward(row, &mut trace);
        Ok(self.order.iter().map(|&i| (i, trace[tick][i])).collect())
    }
    /// List (destination, source) of delayed synapses in deterministic order.
    pub fn delays(&self) -> Vec<(Node, Node)> {
        let mut edges = vec![];
        for &dst in &self.order {
            for (s, _) in &self.cells[dst].links {
                if let Source::Previous(src) = *s {
                    edges.push((dst, src));
                }
            }
        }
        edges.sort_unstable();
        edges
    }
    /// A diagnostic copy; never mutate the frozen subject or expose a trainable cut.
    pub fn silenced(&self, edges: &[(Node, Node)]) -> Result<Self> {
        let mut copy = self.clone();
        for &(dst, src) in edges {
            self.check(dst)?;
            self.check(src)?;
            let (_, w) = copy.cells[dst]
                .links
                .iter_mut()
                .find(|(s, _)| *s == Source::Previous(src))
                .ok_or(Error::InvalidNode)?;
            w.value = 0.;
        }
        copy.freeze();
        Ok(copy)
    }
    pub fn connect(&mut self, dst: Node, source: Source, value: f64) -> Result<()> {
        self.check(dst)?;
        if let Source::Now(i) | Source::Previous(i) = source {
            self.check(i)?;
        }
        if self.cells[dst].frozen {
            return Err(Error::Frozen);
        }
        if !value.is_finite() {
            return Err(Error::InvalidData);
        }
        if self.size().1 >= EDGES {
            return Err(Error::Capacity);
        }
        if self.cells[dst].links.iter().any(|(s, _)| *s == source) {
            return Err(Error::Duplicate);
        }
        self.cells[dst].links.push((source, Weight::new(value)));
        if matches!(source, Source::Now(_)) && !self.reorder() {
            self.cells[dst].links.pop();
            return Err(Error::Cycle);
        }
        Ok(())
    }
    fn reorder(&mut self) -> bool {
        let mut degree = [0; CAP];
        let mut out = vec![Vec::new(); self.cells.len()];
        for (id, c) in self.cells.iter().enumerate() {
            for (s, _) in &c.links {
                if let Source::Now(i) = s {
                    degree[id] += 1;
                    out[*i].push(id);
                }
            }
        }
        let mut ready: VecDeque<_> = self
            .cells
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.live && degree[i] == 0).then_some(i))
            .collect();
        let mut sorted = vec![];
        while let Some(i) = ready.pop_front() {
            sorted.push(i);
            for &j in &out[i] {
                degree[j] -= 1;
                if degree[j] == 0 {
                    ready.push_back(j);
                }
            }
        }
        if sorted.len() != self.order.len() {
            return false;
        }
        self.order = sorted;
        true
    }
    /// Disconnect one incoming edge, sweep cells unreachable from the roots, never recycle IDs.
    pub fn prune(&mut self, dst: Node, source: Source, roots: &[Node]) -> Result<()> {
        self.check(dst)?;
        if self.cells[dst].frozen {
            return Err(Error::Frozen);
        }
        if roots.is_empty() {
            return Err(Error::InvalidData);
        }
        for &i in roots {
            self.check(i)?;
        }
        let links = &mut self.cells[dst].links;
        let index = links
            .iter()
            .position(|(s, _)| *s == source)
            .ok_or(Error::InvalidNode)?;
        links.remove(index);
        let mut stack = roots.to_vec();
        stack.extend(self.order.iter().copied().filter(|&i| self.cells[i].frozen));
        let mut keep = [false; CAP];
        while let Some(i) = stack.pop() {
            if keep[i] {
                continue;
            }
            keep[i] = true;
            for (src, _) in &self.cells[i].links {
                if let Source::Now(j) | Source::Previous(j) = src {
                    stack.push(*j);
                }
            }
        }
        for &id in &self.order {
            if !keep[id] {
                self.cells[id].live = false;
                self.cells[id].links.clear();
            }
        }
        self.order.retain(|&id| keep[id]);
        Ok(())
    }
    fn forward(&self, row: Sequence, trace: &mut Trace) {
        for t in 1..=row.ticks {
            for &id in &self.order {
                let c = &self.cells[id];
                let mut sum = c.bias.value;
                for (s, w) in &c.links {
                    sum += w.value * signal(*s, trace, t, row);
                }
                trace[t][id] = sum.tanh();
            }
        }
    }
    pub fn output(&self, row: Example, head: Node) -> Result<f64> {
        self.check(head)?;
        if !row.valid() {
            return Err(Error::InvalidData);
        }
        let mut trace = [[0.; CAP]; TICKS + 1];
        self.forward(row.into(), &mut trace);
        Ok(trace[row.ticks][head])
    }
    fn accumulate(&mut self, row: Sequence, head: Node, trace: &Trace, adj: &mut Trace) {
        adj[row.ticks][head] = trace[row.ticks][head] - row.target();
        for t in (1..=row.ticks).rev() {
            for &i in self.order.iter().rev() {
                let g = adj[t][i] * (1. - trace[t][i] * trace[t][i]);
                adj[t][i] = 0.;
                if g == 0. {
                    continue;
                }
                let c = &mut self.cells[i];
                if !c.frozen {
                    c.bias.grad += g;
                }
                for (s, w) in &mut c.links {
                    if !c.frozen {
                        w.grad += g * signal(*s, trace, t, row);
                    }
                    match *s {
                        Source::Input => (),
                        Source::Now(j) => adj[t][j] += g * w.value,
                        Source::Previous(j) if t > 1 => adj[t - 1][j] += g * w.value,
                        Source::Previous(_) => (),
                    }
                }
            }
        }
    }
    pub fn fit(&mut self, head: Node, rows: &[Example], steps: usize) -> Result<()> {
        if !rows.iter().all(|e| e.valid()) {
            return Err(Error::InvalidData);
        }
        self.fit_sequences(
            head,
            &rows.iter().copied().map(Sequence::from).collect::<Vec<_>>(),
            steps,
        )
    }
    pub fn fit_sequences(&mut self, head: Node, rows: &[Sequence], steps: usize) -> Result<()> {
        self.check(head)?;
        if self.cells[head].frozen {
            return Err(Error::Frozen);
        }
        if !rows.iter().all(|e| e.valid()) || steps > 10000 {
            return Err(Error::InvalidData);
        }
        let ticks = rows
            .iter()
            .map(|r| r.ticks)
            .max()
            .ok_or(Error::InvalidData)?;
        let mut trace = vec![[0.; CAP]; ticks + 1];
        let mut adj = trace.clone();
        for _ in 0..steps {
            for &row in rows {
                self.forward(row, &mut trace);
                self.accumulate(row, head, &trace, &mut adj);
            }
            for &id in &self.order {
                let c = &mut self.cells[id];
                if !c.frozen {
                    c.bias.step(rows.len() as f64);
                    for (_, w) in &mut c.links {
                        w.step(rows.len() as f64);
                    }
                }
            }
        }
        Ok(())
    }
    /// Exact local restart comparison, including signed zero, moments and optimizer ages.
    pub fn identical(&self, other: &Self) -> bool {
        let bits = |w: &Weight| {
            [
                w.value.to_bits(),
                w.m.to_bits(),
                w.v.to_bits(),
                w.grad.to_bits(),
            ]
        };
        self == other
            && self.cells.iter().zip(&other.cells).all(|(a, b)| {
                bits(&a.bias) == bits(&b.bias)
                    && a.links
                        .iter()
                        .zip(&b.links)
                        .all(|(x, y)| bits(&x.1) == bits(&y.1))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bptt_matches_differences() -> Result<()> {
        let mut g = Graph::default();
        let h = g.add(-0.13)?;
        let a = g.add(0.19)?;
        g.connect(a, Source::Input, 0.42)?;
        g.connect(h, Source::Now(a), -0.8)?;
        g.connect(a, Source::Previous(h), 0.3)?;
        g.connect(a, Source::Previous(a), -0.2)?;
        let row = Example {
            bits: 11,
            ticks: 5,
            label: true,
        };
        let mut trace = [[0.; CAP]; TICKS + 1];
        let mut adj = trace;
        g.forward(row.into(), &mut trace);
        g.accumulate(row.into(), h, &trace, &mut adj);
        for (i, c) in g.cells.iter().enumerate() {
            for j in 0..=c.links.len() {
                let get = |m: &mut Graph, d: f64| -> f64 {
                    let cell = &mut m.cells[i];
                    let w = if j == 0 {
                        &mut cell.bias
                    } else {
                        &mut cell.links[j - 1].1
                    };
                    w.value += d;
                    w.grad
                };
                let mut p = g.clone();
                let mut n = g.clone();
                let analytic = get(&mut p, 1e-6);
                get(&mut n, -1e-6);
                let derivative =
                    ((p.output(row, h)? - 1.).powi(2) - (n.output(row, h)? - 1.).powi(2)) / 4e-6;
                assert!((derivative - analytic).abs() < 1e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn gradient_crosses_all_63_delays() -> Result<()> {
        let mut g = Graph::default();
        for i in 0..64 {
            let n = g.add(0.)?;
            g.connect(
                n,
                if i == 0 {
                    Source::Input
                } else {
                    Source::Previous(i - 1)
                },
                if i == 0 { 0.07 } else { 1. },
            )?;
        }
        let r = Sequence {
            bits: 1 << 63,
            ticks: 64,
            label: true,
        };
        let mut trace = vec![[0.; CAP]; 65];
        let mut adj = trace.clone();
        g.forward(r, &mut trace);
        g.accumulate(r, 63, &trace, &mut adj);
        let grad = g.cells[0].links[0].1.grad;
        let loss = |delta: f64| {
            let mut m = g.clone();
            m.cells[0].links[0].1.value += delta;
            let mut forward = vec![[0.; CAP]; 65];
            m.forward(r, &mut forward);
            (forward[64][63] - 1.).powi(2) / 2.
        };
        assert!(grad.abs() > 0.1);
        assert!((grad - (loss(1e-6) - loss(-1e-6)) / 2e-6).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn local_patch_breaks_compensating_descendants() -> Result<()> {
        use crate::{archive::Archive, horizon::noise};
        for seed in 41..=43 {
            let snapshot = |inverted| -> Result<Graph> {
                let a = Archive::train(seed, inverted)?;
                a.snapshot_for_test(32)
            };
            let clean = snapshot(None)?;
            let mut local = snapshot(Some(16))?;
            assert!(clean.cells[17].links[0].1.value > 0.);
            assert!(local.cells[17].links[0].1.value < 0.);
            local.cells[16] = clean.cells[16].clone();
            for i in 0..256 {
                let x = noise(seed * 100_000 + i);
                for bits in [x, x ^ (1 << 32)] {
                    let row = Sequence {
                        bits,
                        ticks: 64,
                        label: false,
                    };
                    let states = local.sequence_states(row, 64)?;
                    assert_eq!(states[16].0, 16);
                    assert_eq!(states[16].1 >= 0., bits & (1 << 16) != 0);
                    assert_ne!(states[32].1 >= 0., bits & (1 << 32) != 0);
                }
            }
        }
        Ok(())
    }
}
