//! Candidate generation and selection receive only the designated support examples.
use crate::graph::{Error, Example, Graph, Node, Result, Source};
use std::cmp::Ordering;
pub mod relay;

#[derive(Clone, Copy, Debug)]
pub struct Task {
    delay: u8,
    op: u8,
}
impl Task {
    pub fn delay(self) -> u8 {
        self.delay
    }
    pub fn op(self) -> u8 {
        self.op
    }
    pub fn all() -> impl Iterator<Item = Self> {
        (1..=3).flat_map(|delay| (0..5).map(move |op| Task { delay, op }))
    }
    pub fn label(self, x: u8) -> bool {
        let a = x & (1 << self.delay) != 0;
        let b = x & 1 != 0;
        [a && b, a || b, a != b, a && !b, b && !a][self.op as usize]
    }
    pub fn case(self, x: u8, ticks: usize) -> Example {
        Example {
            bits: x,
            ticks,
            label: self.label(x),
        }
    }
    pub fn rows(self, ticks: usize) -> Vec<Example> {
        if !(1..=8).contains(&ticks) {
            return Vec::new();
        }
        (0..1_usize << ticks)
            .map(|x| self.case(x as u8, ticks))
            .collect()
    }
}

struct Rng(u64);
impl Rng {
    fn draw(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) * (2.0 / 9007199254740992.) - 1.
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Score {
    pub wrong: usize,
    pub loss: f64,
}
impl Score {
    fn compare(&self, other: &Self) -> Ordering {
        self.wrong
            .cmp(&other.wrong)
            .then(self.loss.total_cmp(&other.loss))
    }
}
#[derive(Clone, Default, Debug)]
pub struct Cost {
    pub candidates: usize,
    pub rows: usize,
    pub synapse_ticks: usize,
}
#[derive(Clone, Debug)]
pub struct Network {
    pub graph: Graph,
    pub old: Node,
    pub head: Node,
    paths: Vec<(u8, Node)>,
}
impl Network {
    pub fn start(rows: &[Example]) -> Result<Self> {
        let mut graph = Graph::default();
        let old = graph.add(0.)?;
        graph.connect(old, Source::Input, 0.2)?;
        let old_fit: Vec<_> = (0..16)
            .map(|x| Example {
                bits: x,
                ticks: 4,
                label: x & 1 != 0,
            })
            .collect();
        graph.fit(old, &old_fit, 80)?;
        graph.freeze();
        let head = graph.add(0.)?;
        graph.connect(head, Source::Input, 0.2)?;
        graph.fit(head, rows, 40)?;
        Ok(Self {
            graph,
            old,
            head,
            paths: vec![],
        })
    }
    pub fn routes(&self) -> String {
        self.paths
            .iter()
            .map(|(d, _)| char::from(b'0' + d))
            .collect()
    }
    pub fn predict(&self, row: Example) -> Result<bool> {
        Ok(self.graph.output(row, self.head)? >= 0.)
    }
    pub fn actions(&self, rows: &[Example]) -> Result<String> {
        rows.iter()
            .map(|&r| self.predict(r).map(|a| if a { '1' } else { '0' }))
            .collect()
    }
    pub fn score(&self, rows: &[Example]) -> Result<Score> {
        if rows.is_empty() {
            return Err(Error::InvalidData);
        }
        let mut wrong = 0;
        let mut loss = 0.;
        for &row in rows {
            let p = self.graph.output(row, self.head)?;
            wrong += usize::from((p >= 0.) != row.label);
            loss += (p - if row.label { 1. } else { -1. }).powi(2);
        }
        Ok(Score {
            wrong,
            loss: loss / (2. * rows.len() as f64),
        })
    }
    pub fn unchanged_old(&self, base: &Self, rows: &[Example]) -> Result<bool> {
        for &row in rows {
            let p = self.graph.output(row, self.old)?;
            if (p >= 0.) != (row.bits & 1 != 0)
                || p.to_bits() != base.graph.output(row, base.old)?.to_bits()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
    fn extend(&mut self, d: u8, rng: &mut Rng) -> Result<()> {
        let mut src = Source::Input;
        for _ in 0..d {
            let relay = self.graph.add(0.1 * rng.draw())?;
            self.graph.connect(relay, src, 0.9 + 0.25 * rng.draw())?;
            src = Source::Previous(relay);
        }
        let h = self.graph.add(0.5 * rng.draw())?;
        self.graph.connect(h, Source::Input, rng.draw())?;
        if d != 0 {
            self.graph.connect(h, src, rng.draw())?;
        }
        self.graph.connect(self.head, Source::Now(h), 0.)?;
        self.paths.push((d, h));
        Ok(())
    }
    fn dense(&mut self, rng: &mut Rng) -> Result<()> {
        let cells = (0..4)
            .map(|_| self.graph.add(0.5 * rng.draw()))
            .collect::<Result<Vec<_>>>()?;
        for &id in &cells {
            self.graph.connect(id, Source::Input, rng.draw())?;
            for &other in &cells {
                self.graph
                    .connect(id, Source::Previous(other), 0.5 * rng.draw())?;
            }
            self.graph.connect(self.head, Source::Now(id), 0.)?;
        }
        Ok(())
    }
    fn candidate(
        &self,
        rows: &[Example],
        delays: &[u8],
        seed: u64,
        cost: &mut Cost,
    ) -> Result<Self> {
        let mut next = self.clone();
        let mut rng = Rng(seed);
        if delays.is_empty() {
            next.dense(&mut rng)?;
        } else {
            for &d in delays {
                next.extend(d, &mut rng)?;
            }
        }
        self.train_child(next, rows, cost)
    }
    fn train_child(&self, mut next: Self, rows: &[Example], cost: &mut Cost) -> Result<Self> {
        for &r in rows {
            for id in [self.old, self.head] {
                if self.graph.output(r, id)?.to_bits() != next.graph.output(r, id)?.to_bits() {
                    return Err(Error::Invariant);
                }
            }
        }
        cost.candidates += 1;
        cost.rows += rows.len() * 80;
        cost.synapse_ticks +=
            next.graph.size().1 * rows.iter().map(|r| r.ticks).sum::<usize>() * 80;
        next.graph.fit(next.head, rows, 80)?;
        Ok(next)
    }
    pub fn trim(&self, rows: &[Example]) -> Result<Self> {
        let mut current = self.clone();
        for &(_, id) in &self.paths {
            let mut next = current.clone();
            next.graph
                .prune(self.head, Source::Now(id), &[self.old, self.head])?;
            next.paths.retain(|p| p.1 != id);
            let a = current.score(rows)?;
            let b = next.score(rows)?;
            if b.wrong <= a.wrong && b.loss <= a.loss + 0.01 {
                current = next;
            }
        }
        Ok(current)
    }
    pub fn accept(&self, base: &Self, cal: &[Example]) -> Result<bool> {
        Ok(self.unchanged_old(base, cal)?
            && self.score(cal)?.wrong == 0
            && base.score(cal)?.wrong > 0)
    }
}

fn choose(best: &mut Option<(Score, Network)>, model: Network, rows: &[Example]) -> Result<()> {
    let score = model.score(rows)?;
    if best
        .as_ref()
        .map_or(true, |(s, _)| score.compare(s).is_lt())
    {
        *best = Some((score, model));
    }
    Ok(())
}
pub struct Search {
    pub best: Network,
    pub rounds: Vec<(String, Score)>,
    pub cost: Cost,
}
pub fn grow(base: &Network, rows: &[Example], seed: u64) -> Result<Search> {
    let mut best = Some((base.score(rows)?, base.clone()));
    let mut current = base.clone();
    let mut cost = Cost::default();
    let mut rounds = vec![];
    for round in 0..3 {
        let mut selected = None;
        for d in 1..=3 {
            let trial = current.candidate(rows, &[d], seed.wrapping_add(round * 100), &mut cost)?;
            choose(&mut selected, trial, rows)?;
        }
        let (score, winner) = selected.ok_or(Error::Invariant)?;
        rounds.push((winner.routes(), score));
        choose(&mut best, winner.clone(), rows)?;
        current = winner;
    }
    Ok(Search {
        best: best.ok_or(Error::Invariant)?.1,
        rounds,
        cost,
    })
}
pub fn controls(
    base: &Network,
    rows: &[Example],
    seed: u64,
) -> Result<Vec<(&'static str, Network, Cost)>> {
    let mut models = vec![("start", base.clone(), Cost::default())];
    for (name, k, starts) in [
        ("no_delay", 0, 1),
        ("k1", 1, 1),
        ("k2", 2, 1),
        ("k4", 4, 1),
        ("k2_restart", 2, 3),
        ("dense", -1, 1),
    ] {
        let mut cost = Cost::default();
        let mut best = None;
        let paths = if k == 0 {
            vec![0; 3]
        } else {
            (0..k).flat_map(|_| 1..=3).collect()
        };
        for j in 0..starts {
            choose(
                &mut best,
                base.candidate(rows, &paths, seed.wrapping_add(100 * j), &mut cost)?,
                rows,
            )?;
        }
        models.push((name, best.ok_or(Error::Invariant)?.1, cost));
    }
    Ok(models)
}

/// Add a single recurrent cell per candidate, without a lag-chain template.
/// The wiring string lists the previous-tick source ID of each successive bud.
pub fn buds(
    base: &Network,
    rows: &[Example],
    seed: u64,
    width: usize,
) -> Result<(Network, String, Cost)> {
    search_buds(base, rows, seed, width, Retention::Wire)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retention {
    Wire,
    Novel,
    Chain,
    Random,
    General,
    Stages,
}

// Minimum sign decoding errors among new cells, independently at three lags.
fn transfer(net: &Network, rows: &[Example]) -> Result<[usize; 3]> {
    let mut errors = [[0; 3]; 4];
    for &row in rows {
        if row.ticks < 4 {
            return Err(Error::InvalidData);
        }
        for (id, x) in net.graph.states(row, row.ticks)? {
            if id < 2 {
                continue;
            }
            let counts = errors.get_mut(id - 2).ok_or(Error::InvalidNode)?;
            for (i, count) in counts.iter_mut().enumerate() {
                *count += usize::from((x >= 0.) != (row.bits & (2 << i) != 0));
            }
        }
    }
    let mut result = [rows.len(); 3];
    for counts in errors.iter().take(net.graph.size().0 - 2) {
        for (best, &n) in result.iter_mut().zip(counts) {
            *best = (*best).min(n.min(rows.len() - n));
        }
    }
    Ok(result)
}

fn protected(
    mut trials: Vec<(Score, Network, String)>,
    rows: &[Example],
    policy: Retention,
) -> Result<Vec<(Network, String)>> {
    let (_, first, wire) = trials.remove(0);
    let mut kept = vec![(first, wire)];
    let mut ranks = trials
        .iter()
        .map(|(_, m, _)| transfer(m, rows))
        .collect::<Result<Vec<_>>>()?;
    for i in 0..2 {
        let pick = (0..trials.len())
            .min_by_key(|&j| {
                if policy == Retention::Stages {
                    (false, ranks[j][i])
                } else {
                    (
                        kept.iter().any(|(_, w)| *w == trials[j].2),
                        ranks[j].iter().sum(),
                    )
                }
            })
            .ok_or(Error::Invariant)?;
        ranks.remove(pick);
        let (_, m, w) = trials.remove(pick);
        kept.push((m, w));
    }
    Ok(kept)
}

fn signature(net: &Network) -> Result<u64> {
    let mut bits = 0u64;
    for x in 0..16 {
        let row = Example {
            ticks: 4,
            bits: x,
            label: false,
        };
        for (id, v) in net.graph.states(row, 4)? {
            if id >= 2 {
                bits |= u64::from(v >= 0.) << (16 * (id - 2) + x as usize);
            }
        }
    }
    Ok(bits)
}

fn diverse(trials: Vec<(Score, Network, String)>, width: usize) -> Result<Vec<(Network, String)>> {
    let mut pool = trials
        .into_iter()
        .map(|(_, m, w)| Ok((signature(&m)?, m, w)))
        .collect::<Result<Vec<_>>>()?;
    let mut kept = Vec::new();
    let mut signatures: Vec<u64> = Vec::new();
    for _ in 0..width {
        let mut pick = 0;
        let mut best = 0;
        for (i, (sig, _, _)) in pool.iter().enumerate() {
            let distance = signatures
                .iter()
                .map(|s| (s ^ sig).count_ones())
                .min()
                .unwrap_or(0);
            if distance > best {
                best = distance;
                pick = i;
            }
        }
        let (sig, model, wire) = pool.remove(pick);
        signatures.push(sig);
        kept.push((model, wire));
    }
    Ok(kept)
}

pub fn search_buds(
    base: &Network,
    rows: &[Example],
    seed: u64,
    width: usize,
    policy: Retention,
) -> Result<(Network, String, Cost)> {
    if !matches!(width, 1 | 3) || base.graph.size() != (2, 2) || base.old != 0 || base.head != 1 {
        return Err(Error::InvalidData);
    }
    let mut parents = vec![(base.clone(), String::new())];
    let mut cost = Cost::default();
    let mut best = (base.score(rows)?, base.clone(), String::new());
    for round in 0..4_usize {
        let mut trials = vec![];
        for (rank, (parent, wire)) in parents.iter().enumerate() {
            for j in 0..(12 / parents.len()) {
                let mut rng = Rng(seed.wrapping_add((1000 * round + 100 * rank + j) as u64));
                let mut next = parent.clone();
                let h = next.graph.add(0.5 * rng.draw())?;
                if h != round + 2 {
                    return Err(Error::InvalidData);
                }
                let src = if policy == Retention::Chain {
                    [0, 2, 3, 3][round]
                } else {
                    (seed as usize % (h + 1) + round + j) % (h + 1)
                };
                next.graph.connect(h, Source::Input, rng.draw())?;
                next.graph.connect(h, Source::Previous(src), rng.draw())?;
                next.graph.connect(parent.head, Source::Now(h), 0.)?;
                let model = parent.train_child(next, rows, &mut cost)?;
                trials.push((model.score(rows)?, model, format!("{wire}{src}")));
            }
        }
        trials.sort_by(|a, b| a.0.compare(&b.0));
        if trials[0].0.compare(&best.0).is_lt() {
            best = trials[0].clone();
        }
        if policy == Retention::Random {
            let mut rng = Rng(seed.wrapping_add(701 + round as u64));
            for i in (1..trials.len()).rev() {
                let j = ((rng.draw() + 1.) * 0.5 * (i + 1) as f64) as usize;
                trials.swap(i, j);
            }
            parents = trials
                .into_iter()
                .take(width)
                .map(|(_, m, w)| (m, w))
                .collect();
            continue;
        }
        if width == 3 && matches!(policy, Retention::General | Retention::Stages) {
            parents = protected(trials, rows, policy)?;
            continue;
        }
        if policy == Retention::Novel {
            parents = diverse(trials, width)?;
            continue;
        }
        parents.clear();
        let mut repeats = vec![];
        for (_, model, wire) in trials {
            if parents.iter().any(|(_, s)| *s == wire) {
                repeats.push((model, wire));
            } else {
                parents.push((model, wire));
            }
            if parents.len() == width {
                break;
            }
        }
        parents.extend(repeats.into_iter().take(width - parents.len()));
    }
    Ok((best.1, best.2, cost))
}
