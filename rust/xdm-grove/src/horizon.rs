//! Deterministic stress inputs and sign-only taps; never select on the final lengths.
use crate::diagnostics::Probe;
use crate::graph::{Error, Example, Node, Result, Sequence};
use crate::growth::Network;

pub fn noise(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub fn stress(ticks: usize) -> Result<Vec<Sequence>> {
    if !matches!(ticks, 16 | 32 | 64) {
        return Err(Error::InvalidData);
    }
    let mask = (1 << (ticks - 4)) - 1;
    let mut prefixes = vec![
        0,
        mask,
        0xaaaa_aaaa_aaaa_aaaa & mask,
        0x5555_5555_5555_5555 & mask,
        0x0f0f_0f0f_0f0f_0f0f & mask,
        0xf0f0_f0f0_f0f0_f0f0 & mask,
        1 << (ticks - 5),
        1,
    ];
    for i in 0..64 {
        let n = noise(ticks as u64 * 100 + i) & mask;
        if !prefixes.contains(&n) {
            prefixes.push(n);
        }
        if prefixes.len() == 16 {
            break;
        }
    }
    if prefixes.len() != 16 {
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

pub fn state(net: &Network, row: Sequence, tick: usize, id: Node) -> Result<f64> {
    net.graph
        .sequence_states(row, tick)?
        .into_iter()
        .find(|(i, _)| *i == id)
        .map(|(_, x)| x)
        .ok_or(Error::InvalidNode)
}

pub fn select_nine(parent: &Network) -> Result<Probe> {
    rank_nine(parent)?
        .into_iter()
        .next()
        .ok_or(Error::InvalidNode)
}
pub fn rank_nine(parent: &Network) -> Result<Vec<Probe>> {
    let mut errors = std::collections::BTreeMap::new();
    for bits in 0..512 {
        let row = Sequence {
            bits,
            ticks: 9,
            label: false,
        };
        for (node, v) in parent.graph.sequence_states(row, 8)? {
            if node != parent.head && node != parent.old {
                *errors.entry(node).or_insert(0usize) += usize::from((v >= 0.) != (bits & 8 != 0));
            }
        }
    }
    let mut ranks: Vec<_> = errors
        .into_iter()
        .map(|(n, e)| (e.min(512 - e), n, e > 256))
        .collect();
    ranks.sort_unstable();
    Ok(ranks
        .into_iter()
        .map(|(_, node, invert)| Probe {
            node,
            invert,
            before: 1,
            lag: 3,
        })
        .collect())
}

pub fn majority(parent: &Network, p: Probe, rows: &[Example]) -> Result<[bool; 4]> {
    let mut votes = [0isize; 4];
    for &r in rows {
        let cell = 2 * usize::from(p.decode(parent, r)?) + usize::from(r.bits & 1);
        votes[cell] += if r.label { 1 } else { -1 };
    }
    Ok(votes.map(|v| v > 0))
}
