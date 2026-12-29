//! Counterfactual learning value. The selector cannot see the target or held-out traces.
use crate::graph::{Error, Example, Result};
use crate::growth::{grow, Network, Task};
use std::rc::Rc;

pub const SUPPORT: [u8; 4] = [0, 3, 12, 15];
pub const QUESTIONS: [u8; 4] = [1, 4, 10, 13];
pub const AUDIT: [u8; 6] = [2, 5, 7, 8, 11, 14];

/// A single trusted, local evidence slot. Each slot has an independent identity.
pub struct Slot {
    version: Rc<()>,
    answer: Example,
}
pub struct Candidate {
    version: Rc<()>,
    model: Network,
}
impl Slot {
    pub fn new(answer: Example) -> Self {
        Self {
            version: Rc::new(()),
            answer,
        }
    }
    pub fn revise(&mut self, label: bool) {
        self.answer.label = label;
        self.version = Rc::new(());
    }
    pub fn train(&self, parent: &Parent) -> Result<Candidate> {
        Ok(Candidate {
            version: self.version.clone(),
            model: parent.learn(&[self.answer])?,
        })
    }
    pub fn current<'a>(&'a self, c: &'a Candidate) -> Result<&'a Network> {
        if !Rc::ptr_eq(&self.version, &c.version) {
            return Err(Error::Stale);
        }
        Ok(&c.model)
    }
}
pub struct Parent {
    base: Network,
    support: Vec<Example>,
    seed: u64,
}
impl Parent {
    pub fn new(support: Vec<Example>, seed: u64) -> Result<Self> {
        if support.len() != SUPPORT.len()
            || !support
                .iter()
                .zip(SUPPORT)
                .all(|(r, x)| r.ticks == 4 && r.bits == x)
        {
            return Err(Error::InvalidData);
        }
        Ok(Self {
            base: Network::start(&support)?,
            support,
            seed,
        })
    }
    pub fn learn(&self, extra: &[Example]) -> Result<Network> {
        let mut rows = self.support.clone();
        for &row in extra {
            if row.ticks != 4
                || !QUESTIONS.contains(&row.bits)
                || rows.iter().any(|e| e.bits == row.bits)
            {
                return Err(Error::InvalidData);
            }
            rows.push(row);
        }
        Ok(grow(&self.base, &rows, self.seed)?.best)
    }
    pub fn choose(&self, baseline: &Network) -> Result<Choice> {
        let compatible: Vec<_> = Task::all()
            .filter(|t| self.support.iter().all(|e| e.label == t.label(e.bits)))
            .collect();
        if compatible.is_empty() {
            return Err(Error::InvalidData);
        }
        let expected = |model: &Network, t: Task| -> Result<usize> {
            let mut wrong = 0;
            for x in AUDIT {
                let r = t.case(x, 4);
                wrong += usize::from(model.predict(r)? != r.label);
            }
            Ok(wrong)
        };
        let mut initial = 0;
        for &t in &compatible {
            initial += expected(baseline, t)?;
        }
        let mut best = initial * 10;
        let mut pick = None;
        let mut split = 0;
        let mut disagreement = 0;
        let mut simulations = 0;
        for (i, x) in QUESTIONS.into_iter().enumerate() {
            let yes = compatible.iter().filter(|t| t.label(x)).count();
            let gain = yes * (compatible.len() - yes);
            if gain > split {
                split = gain;
                disagreement = i;
            }
            let mut cost = compatible.len();
            for label in [false, true] {
                let matching: Vec<_> = compatible.iter().filter(|t| t.label(x) == label).collect();
                if matching.is_empty() {
                    continue;
                }
                let model = self.learn(&[Example {
                    bits: x,
                    ticks: 4,
                    label,
                }])?;
                simulations += 1;
                for &t in matching {
                    cost += 10 * expected(&model, t)?;
                }
            }
            if cost < best {
                best = cost;
                pick = Some(i);
            }
        }
        Ok(Choice {
            pick,
            disagreement,
            simulations,
            compatible: compatible.len(),
        })
    }
}
#[derive(Debug, PartialEq)]
pub struct Choice {
    pub pick: Option<usize>,
    pub disagreement: usize,
    pub simulations: usize,
    pub compatible: usize,
}

pub fn recovery(
    parent: &Parent,
    truth: Example,
    clean: &Network,
    final_set: &[Example],
) -> Result<usize> {
    let sibling = Slot::new(truth);
    let independent = sibling.train(parent)?;
    let mut slot = Slot::new(Example {
        label: !truth.label,
        ..truth
    });
    let dirty = slot.train(parent)?;
    let changes = slot
        .current(&dirty)?
        .actions(final_set)?
        .chars()
        .zip(clean.actions(final_set)?.chars())
        .filter(|(a, b)| a != b)
        .count();
    slot.revise(truth.label);
    if !matches!(slot.current(&dirty), Err(Error::Stale))
        || !matches!(slot.current(&independent), Err(Error::Stale))
    {
        return Err(Error::Invariant);
    }
    let restored = slot.train(parent)?;
    for net in [slot.current(&restored)?, sibling.current(&independent)?] {
        if !net.graph.identical(&clean.graph)
            || net.routes() != clean.routes()
            || net.actions(final_set)? != clean.actions(final_set)?
        {
            return Err(Error::Invariant);
        }
    }
    Ok(changes)
}
