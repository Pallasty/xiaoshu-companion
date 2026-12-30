//! C15: compare sign, threshold and continuous access to frozen features.
use crate::graph::{Error, Example, Node, Result, Sequence};
use crate::growth::{Network, Task};
use crate::horizon::{noise, state};

/// Unique prefixes, then all four-bit tails in numeric order.
pub fn pool(ticks: usize) -> Result<Vec<Sequence>> {
    let n = match ticks {
        11 | 13 => 16,
        17 | 29 | 53 => 32,
        _ => return Err(Error::InvalidData),
    };
    let mut prefixes = std::collections::BTreeSet::new();
    for i in 0..256 {
        prefixes.insert(noise(10_000 * ticks as u64 + i) & ((1 << (ticks - 4)) - 1));
        if prefixes.len() == n {
            break;
        }
    }
    if prefixes.len() != n {
        return Err(Error::Invariant);
    }
    Ok(prefixes
        .into_iter()
        .flat_map(|p| {
            (0..16).map(move |tail| Sequence {
                bits: (p << 4) | tail,
                ticks,
                label: false,
            })
        })
        .collect())
}

#[derive(Clone, Copy, Debug)]
enum Rule {
    Constant(bool),
    Split(f64, bool),
}
impl Rule {
    fn predict(self, x: f64) -> bool {
        match self {
            Self::Constant(y) => y,
            Self::Split(cut, reverse) => (x >= cut) ^ reverse,
        }
    }
    fn fit(mut rows: Vec<(f64, bool)>) -> Result<Self> {
        if rows.is_empty() {
            return Err(Error::InvalidData);
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut choices = vec![Self::Constant(false), Self::Constant(true)];
        for w in rows.windows(2) {
            if w[0].0 < w[1].0 {
                let cut = (w[0].0 + w[1].0) / 2.;
                choices.extend([Self::Split(cut, false), Self::Split(cut, true)]);
            }
        }
        choices
            .into_iter()
            .min_by_key(|c| rows.iter().filter(|(x, y)| c.predict(*x) != *y).count())
            .ok_or(Error::Invariant)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Threshold {
    pub node: Node,
    by_current: [Rule; 2],
}
impl Threshold {
    pub fn fit(parent: &Network, node: Node, fit: &[Example]) -> Result<Self> {
        let mut groups = [Vec::new(), Vec::new()];
        for &r in fit {
            if r.ticks < 2 || r.ticks > 8 {
                return Err(Error::InvalidData);
            }
            let x = state(parent, r.into(), r.ticks - 1, node)?;
            groups[(r.bits & 1) as usize].push((x, r.label));
        }
        let [a, b] = groups;
        Ok(Self {
            node,
            by_current: [Rule::fit(a)?, Rule::fit(b)?],
        })
    }
    pub fn predict(self, x: f64, current: bool) -> bool {
        self.by_current[usize::from(current)].predict(x)
    }
    /// Sees task actions but no historical-bit labels or lag argument.
    pub fn select(parent: &Network, fit: &[Example], task: Task) -> Result<Self> {
        let rows = pool(11)?;
        let first = fit.first().ok_or(Error::InvalidData)?;
        let mut best = None;
        for (node, _) in parent.graph.states(*first, first.ticks)? {
            if node == parent.old || node == parent.head {
                continue;
            }
            let candidate = Self::fit(parent, node, fit)?;
            let mut wrong = 0usize;
            for &r in &rows {
                let x = state(parent, r, 10, node)?;
                wrong +=
                    usize::from(candidate.predict(x, r.bits & 1 != 0) != task.label(r.bits as u8));
            }
            let key = (wrong, node);
            if best.as_ref().map_or(true, |(k, _)| key < *k) {
                best = Some((key, candidate));
            }
        }
        best.map(|(_, c)| c).ok_or(Error::InvalidNode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn threshold_handles_offset_inversion_and_ties() -> Result<()> {
        let rule = Rule::fit(vec![(0.25, true), (0.45, true), (0.8, false)])?;
        assert!(rule.predict(0.5));
        assert!(!rule.predict(0.7));
        let tied = Rule::fit(vec![(0.4, false), (0.4, true)])?;
        assert!(!tied.predict(0.4));
        assert!(!tied.predict(-1.));
        Ok(())
    }
}
