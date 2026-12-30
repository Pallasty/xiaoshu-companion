//! C15: a fixed, taught delay DAG with separate runtime and lesson dependencies.
use crate::graph::{Error, Graph, Node, Result, Sequence, Source};
use crate::horizon::noise;
use std::rc::Rc;

pub const NAMES: &str = "ABCDEFGHJKL";
pub const COUNT: usize = NAMES.len();
const B: usize = 1;
const H: usize = 7;
const WIRES: [&[Node]; COUNT] = [
    &[],
    &[0],
    &[0],
    &[1],
    &[2],
    &[4],
    &[3, 2],
    &[2],
    &[7, 0],
    &[6],
    &[8],
];
const STEPS: usize = 80;
type Mask = [bool; COUNT];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    Full,
    Local,
    Wire,
    Closure,
    Exact,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    Zero,
    Jitter,
}
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub seed: u64,
    pub init: Init,
}
#[derive(Default, Debug)]
pub struct Cost {
    pub trained: String,
    pub parameters: usize,
    pub fit_visits: usize,
    pub proof_visits: usize,
    pub teacher_visits: usize,
}

/// Include H's teacher even though H's only incoming synapse is from C.
pub fn affected(include_teacher: bool) -> Mask {
    let mut marked = [false; COUNT];
    for (i, parents) in WIRES.iter().enumerate() {
        marked[i] = i == B || (i == H && include_teacher) || parents.iter().any(|&p| marked[p]);
    }
    marked
}
fn check_topology() -> Result<()> {
    let mut depths = [0usize; COUNT];
    for (i, parents) in WIRES.iter().enumerate() {
        for &p in *parents {
            if p >= i {
                return Err(Error::Cycle);
            }
            depths[i] = depths[i].max(1 + depths[p]);
        }
        if depths[i] > 4 {
            return Err(Error::InvalidData);
        }
    }
    Ok(())
}
pub fn truth(bits: u64) -> Mask {
    let [a, b, c, d, e] = std::array::from_fn(|i| bits & (1 << i) != 0);
    [a, b, b, c, c, d, d || c, c, d && b, e || d, e && c]
}
fn domain(ticks: usize, prefix: u64) -> Vec<Sequence> {
    (0..32)
        .map(|tail| Sequence {
            bits: (prefix << 5) | tail,
            ticks,
            label: false,
        })
        .collect()
}
fn values(g: &Graph, r: Sequence, tick: usize) -> Result<[f64; COUNT]> {
    let mut state = [0.; COUNT];
    for (i, x) in g.sequence_states(r, tick)? {
        state[i] = x;
    }
    Ok(state)
}

// Every node is a pure function of the last <=5 inputs at any admissible tick.
// Children are trained from final-tick losses only, with the prefix frozen.
// For H only the teacher sign matters. Never infer equivalence from sampled actions.
fn changes(old: &Graph, new: &Graph, n: Node, cost: &mut Cost) -> Result<(bool, bool)> {
    let mut activation = false;
    let mut sign = false;
    for row in domain(5, 0) {
        let x = values(old, row, 5)?[n];
        let y = values(new, row, 5)?[n];
        activation |= x.to_bits() != y.to_bits();
        sign |= (x >= 0.) != (y >= 0.);
        cost.proof_visits += 5 * (old.size().1 + new.size().1);
    }
    Ok((activation, sign))
}

impl Setup {
    fn support(self) -> Vec<Sequence> {
        let mut rows = domain(7, noise(self.seed) & 3);
        rows.sort_by_key(|r| noise(self.seed.wrapping_mul(32).wrapping_add(r.bits)));
        rows
    }
    fn initial(self, i: usize, k: usize) -> f64 {
        match self.init {
            Init::Zero => 0.,
            Init::Jitter => {
                (noise(self.seed.wrapping_mul(100).wrapping_add((3 * i + k) as u64)) % 401) as f64
                    / 1000.
                    - 0.2
            }
        }
    }
    fn build(self, inverted: bool, prior: Option<(&Graph, Plan)>) -> Result<(Graph, Cost)> {
        check_topology()?;
        let mut g = Graph::default();
        let mut cost = Cost::default();
        let mut changed = [false; COUNT];
        let mut teacher_changed = false;
        let mut rows = self.support();
        for (i, parents) in WIRES.iter().enumerate() {
            if let Some((old, plan)) = prior {
                let train = match plan {
                    Plan::Full => true,
                    Plan::Local => i == B,
                    Plan::Wire => affected(false)[i],
                    Plan::Closure => affected(true)[i],
                    Plan::Exact => {
                        i == B || parents.iter().any(|&p| changed[p]) || (i == H && teacher_changed)
                    }
                };
                if !train {
                    g.reuse_next(old)?;
                    continue;
                }
            }
            for r in &mut rows {
                r.label = if i == H {
                    cost.teacher_visits += r.ticks * g.size().1;
                    values(&g, *r, r.ticks - 1)?[B] >= 0.
                } else {
                    truth(r.bits)[i] ^ (i == B && inverted)
                };
            }
            let id = g.add(0.)?;
            if id != i {
                return Err(Error::Invariant);
            }
            if i == 0 {
                g.connect(i, Source::Input, self.initial(i, 0))?;
            }
            for (k, &p) in parents.iter().enumerate() {
                g.connect(i, Source::Previous(p), self.initial(i, k))?;
            }
            g.fit_sequences(i, &rows, STEPS)?;
            g.freeze();
            cost.trained.push(NAMES.as_bytes()[i] as char);
            cost.parameters += 1 + parents.len().max(1);
            cost.fit_visits += STEPS * g.size().1 * rows.iter().map(|r| r.ticks).sum::<usize>();
            if let Some((old, Plan::Exact)) = prior {
                if WIRES.iter().any(|p| p.contains(&i)) || i == B {
                    let (different, sign) = changes(old, &g, i, &mut cost)?;
                    changed[i] = different;
                    if i == B {
                        teacher_changed = sign;
                    }
                }
            }
        }
        Ok((g, cost))
    }
}

#[derive(Debug)]
pub struct Outcome {
    pub cost: Cost,
    pub wrong: [usize; COUNT],
    pub lost: usize,
    pub gained: usize,
    pub same_as_clean: bool,
}
/// Offline interventions only. Raw Local/Wire controls cannot be published.
pub fn compare(setup: Setup, plan: Plan) -> Result<Outcome> {
    let (old, _) = setup.build(true, None)?;
    let (clean, _) = setup.build(false, None)?;
    let (next, cost) = setup.build(false, Some((&old, plan)))?;
    let mut out = Outcome {
        cost,
        wrong: [0; COUNT],
        lost: 0,
        gained: 0,
        same_as_clean: next.identical(&clean),
    };
    for ticks in [19, 37, 61] {
        let mut seen = std::collections::BTreeSet::new();
        for j in 0..8 {
            let prefix = noise(ticks as u64 * 100 + j) & ((1 << (ticks - 5)) - 1);
            if !seen.insert(prefix) {
                return Err(Error::Invariant);
            }
            for row in domain(ticks, prefix) {
                let a = values(&old, row, ticks)?;
                let b = values(&next, row, ticks)?;
                let target = truth(row.bits);
                for i in 0..COUNT {
                    if !affected(true)[i] && a[i].to_bits() != b[i].to_bits() {
                        return Err(Error::Invariant);
                    }
                    let good = (a[i] >= 0.) == target[i];
                    let now = (b[i] >= 0.) == target[i];
                    out.wrong[i] += usize::from(!now);
                    out.lost += usize::from(good && !now);
                    out.gained += usize::from(!good && now);
                }
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Withdrawn,
    Conflict,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    Initial,
    Paused(Hold),
    Corrected,
}
#[derive(Clone)]
pub struct Ticket {
    node: Node,
    identity: Rc<()>,
}
/// Trusted, in-process host, separate from the diagnostic models.
pub struct Host {
    setup: Setup,
    graph: Graph,
    evidence: Evidence,
    identities: [Rc<()>; COUNT],
}
impl Host {
    pub fn new(setup: Setup) -> Result<Self> {
        Ok(Self {
            setup,
            graph: setup.build(true, None)?.0,
            evidence: Evidence::Initial,
            identities: std::array::from_fn(|_| Rc::new(())),
        })
    }
    pub fn evidence(&self) -> Evidence {
        self.evidence
    }
    fn rotate(&mut self) {
        for (id, affected) in self.identities.iter_mut().zip(affected(true)) {
            if affected {
                *id = Rc::new(());
            }
        }
    }
    pub fn pause(&mut self, reason: Hold) -> Result<()> {
        if self.evidence != Evidence::Initial {
            return Err(Error::Stale);
        }
        self.rotate();
        self.evidence = Evidence::Paused(reason);
        Ok(())
    }
    pub fn issue(&self, node: Node) -> Result<Option<Ticket>> {
        let identity = self.identities.get(node).ok_or(Error::InvalidNode)?;
        if matches!(self.evidence, Evidence::Paused(_)) && affected(true)[node] {
            return Ok(None);
        }
        Ok(Some(Ticket {
            node,
            identity: identity.clone(),
        }))
    }
    pub fn read(&self, ticket: &Ticket, row: Sequence) -> Result<bool> {
        if !Rc::ptr_eq(&ticket.identity, &self.identities[ticket.node]) {
            return Err(Error::Stale);
        }
        if row.ticks < 5 {
            return Err(Error::InvalidData);
        }
        Ok(values(&self.graph, row, row.ticks)?[ticket.node] >= 0.)
    }
    /// A supplied truth table is indexed by the low five input bits.
    /// This study admits only the independently specified b1 correction.
    pub fn correct(&mut self, lesson: &[bool; 32]) -> Result<Cost> {
        if !matches!(self.evidence, Evidence::Paused(_)) {
            return Err(Error::Stale);
        }
        if lesson
            .iter()
            .enumerate()
            .any(|(i, &v)| v != truth(i as u64)[B])
        {
            return Err(Error::InvalidData);
        }
        let (candidate, cost) = self.setup.build(false, Some((&self.graph, Plan::Exact)))?;
        for r in domain(5, 0) {
            if values(&candidate, r, 5)?.map(|v| v >= 0.) != truth(r.bits) {
                return Err(Error::Invariant);
            }
        }
        self.graph = candidate;
        self.rotate();
        self.evidence = Evidence::Corrected;
        Ok(cost)
    }
}
