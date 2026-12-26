//! Distances between persistence diagrams. Points are matched only within their
//! own dimension, to each other or to the diagonal. Essential classes (infinite
//! death) are matched to essential classes by birth; if their numbers differ
//! the distance is infinite. NaN for a diagram with more than `MAX_PAIRS`
//! points or with a pair that is not `birth <= death`.

use crate::persistence::PersistenceDiagram;
use std::collections::BTreeSet;

/// Most points in the two diagrams together.
pub const MAX_PAIRS: usize = 1_000;

type Points = Vec<(f64, f64)>;
type Part = (Points, Points, Option<Vec<f64>>);

/// For each dimension: the finite points of both diagrams, and the distances
/// between their sorted essential births (`None` if the counts differ).
fn split(a: &PersistenceDiagram, b: &PersistenceDiagram) -> Option<Vec<Part>> {
    let ok = |p: &crate::persistence::PersistencePair| p.birth.is_finite() && p.death >= p.birth;
    if a.pairs.len() + b.pairs.len() > MAX_PAIRS || !a.pairs.iter().chain(&b.pairs).all(ok) {
        return None;
    }
    let dims: BTreeSet<usize> = a.pairs.iter().chain(&b.pairs).map(|p| p.dim).collect();
    Some(
        dims.into_iter()
            .map(|dim| {
                let part = |d: &PersistenceDiagram| {
                    let mut finite = Vec::new();
                    let mut births = Vec::new();
                    for p in d.pairs.iter().filter(|p| p.dim == dim) {
                        if p.is_essential() {
                            births.push(p.birth);
                        } else {
                            finite.push((p.birth, p.death));
                        }
                    }
                    births.sort_by(f64::total_cmp);
                    (finite, births)
                };
                let (fa, ea) = part(a);
                let (fb, eb) = part(b);
                let essential = (ea.len() == eb.len())
                    .then(|| ea.iter().zip(&eb).map(|(x, y)| (x - y).abs()).collect());
                (fa, fb, essential)
            })
            .collect(),
    )
}

fn linf(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).abs().max((a.1 - b.1).abs())
}

/// Cost of matching the two sides, each padded with a diagonal slot for every
/// point of the other. `None` marks a pair that may not be matched.
fn costs(
    a: &[(f64, f64)],
    b: &[(f64, f64)],
    pair: impl Fn((f64, f64), (f64, f64)) -> f64,
    diagonal: impl Fn((f64, f64)) -> f64,
) -> Vec<Vec<f64>> {
    let n = a.len() + b.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| match (a.get(i), b.get(j)) {
                    (Some(&p), Some(&q)) => pair(p, q),
                    (Some(&p), None) => diagonal(p),
                    (None, Some(&q)) => diagonal(q),
                    (None, None) => 0.0,
                })
                .collect()
        })
        .collect()
}

/// Bottleneck distance with the L-infinity ground distance.
pub fn bottleneck_distance(dg1: &PersistenceDiagram, dg2: &PersistenceDiagram) -> f64 {
    let Some(parts) = split(dg1, dg2) else {
        return f64::NAN;
    };
    let mut worst = 0.0f64;
    for (a, b, essential) in parts {
        let Some(essential) = essential else {
            return f64::INFINITY;
        };
        let cost = costs(&a, &b, linf, |p| (p.1 - p.0) / 2.0);
        let mut levels: Vec<f64> = cost.iter().flatten().copied().collect();
        levels.sort_by(f64::total_cmp);
        levels.dedup();
        // The largest level always allows a perfect matching.
        let first = levels.partition_point(|&t| !perfect(&cost, t));
        let finite = levels.get(first).copied().unwrap_or(0.0);
        worst = essential.into_iter().fold(worst.max(finite), f64::max);
    }
    worst
}

fn perfect(cost: &[Vec<f64>], t: f64) -> bool {
    fn augment(
        u: usize,
        cost: &[Vec<f64>],
        t: f64,
        owner: &mut [Option<usize>],
        seen: &mut [bool],
    ) -> bool {
        for v in 0..cost.len() {
            if cost[u][v] <= t && !seen[v] {
                seen[v] = true;
                if owner[v].is_none_or(|w| augment(w, cost, t, owner, seen)) {
                    owner[v] = Some(u);
                    return true;
                }
            }
        }
        false
    }
    let mut owner = vec![None; cost.len()];
    (0..cost.len()).all(|u| augment(u, cost, t, &mut owner, &mut vec![false; cost.len()]))
}

/// p-Wasserstein distance with the p-norm as ground distance, `p >= 1`.
pub fn wasserstein_distance(dg1: &PersistenceDiagram, dg2: &PersistenceDiagram, p: f64) -> f64 {
    let Some(parts) = split(dg1, dg2) else {
        return f64::NAN;
    };
    if !(p >= 1.0 && p.is_finite()) {
        return f64::NAN;
    }
    if parts.iter().any(|(_, _, e)| e.is_none()) {
        return f64::INFINITY;
    }
    // Scale by the largest coordinate difference so that powers do not overflow.
    let mut scale = 0.0f64;
    for (a, b, essential) in &parts {
        let cost = costs(a, b, linf, |q| (q.1 - q.0) / 2.0);
        scale = cost.iter().flatten().fold(scale, |m, &v| m.max(v));
        scale = essential.iter().flatten().fold(scale, |m, &v| m.max(v));
    }
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let pow = |x: f64| (x.abs() / scale).powf(p);
    let mut total = 0.0;
    for (a, b, essential) in &parts {
        let cost = costs(
            a,
            b,
            |x, y| pow(x.0 - y.0) + pow(x.1 - y.1),
            |q| 2.0 * pow((q.1 - q.0) / 2.0),
        );
        total += assignment(&cost);
        total += essential.iter().flatten().map(|&d| pow(d)).sum::<f64>();
    }
    scale * total.powf(1.0 / p)
}

/// Least total cost of a perfect matching (Hungarian algorithm, O(n^3)).
fn assignment(cost: &[Vec<f64>]) -> f64 {
    let n = cost.len();
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    // row[j] is the row (1-based) matched to column j; column 0 is the start.
    let (mut row, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        row[0] = i;
        let mut j0 = 0;
        let mut min = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        while row[j0] != 0 {
            used[j0] = true;
            let i0 = row[j0];
            let (mut delta, mut j1) = (f64::INFINITY, 0);
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let reduced = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if reduced < min[j] {
                    min[j] = reduced;
                    way[j] = j0;
                }
                if min[j] < delta || j1 == 0 {
                    delta = min[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[row[j]] += delta;
                    v[j] -= delta;
                } else {
                    min[j] -= delta;
                }
            }
            j0 = j1;
        }
        while j0 != 0 {
            let j1 = way[j0];
            row[j0] = row[j1];
            j0 = j1;
        }
    }
    (1..=n).map(|j| cost[row[j] - 1][j - 1]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::PersistencePair;

    fn make_diagram(pairs: Vec<(usize, f64, f64)>) -> PersistenceDiagram {
        PersistenceDiagram::new(
            pairs
                .into_iter()
                .map(|(d, b, dd)| PersistencePair::new(d, b, dd))
                .collect(),
        )
    }

    #[test]
    fn test_bottleneck_identical() {
        let dg = make_diagram(vec![(0, 0.0, 1.0), (1, 0.5, 2.0)]);
        let dist = bottleneck_distance(&dg, &dg);
        assert!(dist < 1e-10);
    }

    #[test]
    fn test_bottleneck_empty() {
        let dg1 = PersistenceDiagram::new(vec![]);
        let dg2 = PersistenceDiagram::new(vec![]);
        let dist = bottleneck_distance(&dg1, &dg2);
        assert!(dist < 1e-10);
    }

    #[test]
    fn test_bottleneck_shifted() {
        let dg1 = make_diagram(vec![(0, 0.0, 1.0)]);
        let dg2 = make_diagram(vec![(0, 0.5, 1.5)]);
        let dist = bottleneck_distance(&dg1, &dg2);
        assert!(dist > 0.0);
        assert!(dist <= 0.5);
    }

    #[test]
    fn test_bottleneck_different_size() {
        let dg1 = make_diagram(vec![(0, 0.0, 1.0)]);
        let dg2 = make_diagram(vec![(0, 0.0, 1.0), (0, 2.0, 3.0)]);
        let dist = bottleneck_distance(&dg1, &dg2);
        // Extra point in dg2 goes to diagonal, distance = 0.5
        assert!(dist >= 0.4);
    }

    #[test]
    fn test_wasserstein_identical() {
        let dg = make_diagram(vec![(0, 0.0, 1.0), (1, 0.5, 2.0)]);
        let dist = wasserstein_distance(&dg, &dg, 1.0);
        assert!(dist < 1e-10);
    }

    #[test]
    fn test_wasserstein_p2() {
        let dg1 = make_diagram(vec![(0, 0.0, 1.0)]);
        let dg2 = make_diagram(vec![(0, 0.0, 1.0)]);
        let dist = wasserstein_distance(&dg1, &dg2, 2.0);
        assert!(dist < 1e-10);
    }

    #[test]
    fn test_bottleneck_symmetry() {
        let dg1 = make_diagram(vec![(0, 0.0, 1.0), (1, 0.5, 2.0)]);
        let dg2 = make_diagram(vec![(0, 0.1, 1.1), (1, 0.6, 2.1)]);
        let d12 = bottleneck_distance(&dg1, &dg2);
        let d21 = bottleneck_distance(&dg2, &dg1);
        assert!((d12 - d21).abs() < 1e-10);
    }
}
