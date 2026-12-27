//! Persistence landscapes. Pairs of every dimension in the diagram are used
//! together, so pass a diagram of one dimension to get its landscape.

use crate::error::{fail, TdaError};
use crate::persistence::PersistenceDiagram;
use serde::{Deserialize, Serialize};

/// Most finite pairs of positive length in one landscape.
pub const MAX_TENTS: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistenceLandscape {
    layers: Vec<Vec<(f64, f64)>>,
}

impl PersistenceLandscape {
    /// Essential pairs and pairs of length 0 are left out.
    pub fn from_diagram(dg: &PersistenceDiagram) -> Result<Self, TdaError> {
        let mut tents = Vec::new();
        for pair in &dg.pairs {
            if !pair.birth.is_finite() || pair.death < pair.birth || pair.death.is_nan() {
                return fail("each pair needs a finite birth and death >= birth");
            }
            if pair.death > pair.birth && !pair.is_essential() {
                tents.push((pair.birth, pair.death));
            }
        }
        if tents.len() > MAX_TENTS {
            return fail(format!("more than {MAX_TENTS} pairs"));
        }
        // Every place where a layer can bend: the ends and peaks of the tents,
        // and where a falling side meets a rising one.
        let mut ts = Vec::new();
        for &(b, d) in &tents {
            ts.extend([b, b / 2.0 + d / 2.0, d]);
            for &(b2, d2) in &tents {
                if b2 >= b && b2 <= d && d2 >= d {
                    ts.push(b2 / 2.0 + d / 2.0);
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        ts.dedup();

        let mut layers = vec![Vec::with_capacity(ts.len()); tents.len()];
        for &t in &ts {
            let mut values: Vec<f64> = tents
                .iter()
                .map(|&(b, d)| (t - b).min(d - t).max(0.0))
                .collect();
            values.sort_by(|a, b| b.total_cmp(a));
            for (layer, v) in layers.iter_mut().zip(values) {
                layer.push((t, v));
            }
        }
        layers.retain(|l| l.iter().any(|&(_, v)| v > 0.0));
        Ok(PersistenceLandscape { layers })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn evaluate(&self, k: usize, t: f64) -> f64 {
        self.layers
            .get(k)
            .map_or(0.0, |l| evaluate_piecewise_linear(l, t))
    }

    pub fn integrate(&self, k: usize) -> f64 {
        self.layers.get(k).map_or(0.0, |l| {
            l.windows(2)
                .map(|w| (w[1].0 - w[0].0) * (w[0].1 + w[1].1) / 2.0)
                .sum()
        })
    }

    /// The Lp norm over all layers, `p >= 1`; NaN otherwise.
    pub fn norm_p(&self, p: f64) -> f64 {
        landscape_distance(self, &PersistenceLandscape { layers: vec![] }, p)
    }
}

fn evaluate_piecewise_linear(pts: &[(f64, f64)], t: f64) -> f64 {
    let i = pts.partition_point(|&(x, _)| x <= t);
    if i == 0 || i == pts.len() {
        return 0.0;
    }
    let ((x0, y0), (x1, y1)) = (pts[i - 1], pts[i]);
    y0 + (t - x0) / (x1 - x0) * (y1 - y0)
}

/// Integral of |f|^p over a segment of length `width` where f runs from `a` to `b`
/// without changing sign.
fn segment_power(a: f64, b: f64, width: f64, p: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    if (a - b).abs() <= 1e-9 * a.max(b) {
        width * ((a + b) / 2.0).powf(p)
    } else {
        width * (b.powf(p + 1.0) - a.powf(p + 1.0)) / ((p + 1.0) * (b - a))
    }
}

/// The Lp distance between two landscapes, `p >= 1`; NaN otherwise.
pub fn landscape_distance(l1: &PersistenceLandscape, l2: &PersistenceLandscape, p: f64) -> f64 {
    if !(p >= 1.0 && p.is_finite()) {
        return f64::NAN;
    }
    let mut total = 0.0;
    for k in 0..l1.num_layers().max(l2.num_layers()) {
        let mut ts: Vec<f64> = [l1, l2]
            .iter()
            .filter_map(|l| l.layers.get(k))
            .flatten()
            .map(|&(t, _)| t)
            .collect();
        ts.sort_by(f64::total_cmp);
        ts.dedup();
        for w in ts.windows(2) {
            let width = w[1] - w[0];
            let a = l1.evaluate(k, w[0]) - l2.evaluate(k, w[0]);
            let b = l1.evaluate(k, w[1]) - l2.evaluate(k, w[1]);
            if a * b < 0.0 {
                let cut = width * a / (a - b);
                total += segment_power(a, 0.0, cut, p) + segment_power(0.0, b, width - cut, p);
            } else {
                total += segment_power(a, b, width, p);
            }
        }
    }
    total.powf(1.0 / p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::PersistencePair;

    fn make_diagram(pairs: Vec<(f64, f64)>) -> PersistenceDiagram {
        PersistenceDiagram::new(
            pairs
                .into_iter()
                .map(|(b, d)| PersistencePair::new(0, b, d))
                .collect(),
        )
    }

    #[test]
    fn test_landscape_construction() {
        let dg = make_diagram(vec![(0.0, 2.0)]);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        assert!(landscape.num_layers() >= 1);
    }

    #[test]
    fn test_landscape_evaluate_peak() {
        let dg = make_diagram(vec![(0.0, 2.0)]);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        // Peak should be at t=1.0 with value 1.0
        let val = landscape.evaluate(0, 1.0);
        assert!((val - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_landscape_evaluate_outside() {
        let dg = make_diagram(vec![(0.0, 2.0)]);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        let val = landscape.evaluate(0, 5.0);
        assert!(val < 0.01);
    }

    #[test]
    fn test_landscape_integrate() {
        let pairs = vec![PersistencePair::new(1, 0.0, 4.0)];
        let dg = PersistenceDiagram::new(pairs);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        assert!(landscape.num_layers() > 0, "expected at least 1 layer");
        // Check the layer has points
        let layer0 = &landscape.layers[0];
        assert!(layer0.len() >= 2, "layer0 has {} points", layer0.len());
        let integ = landscape.integrate(0);
        assert!(integ > 0.0, "integrate returned {}", integ);
    }

    #[test]
    fn test_landscape_empty_diagram() {
        let dg = PersistenceDiagram::new(vec![]);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        assert_eq!(landscape.num_layers(), 0);
    }

    #[test]
    fn test_landscape_multiple_features() {
        let dg = make_diagram(vec![(0.0, 2.0), (1.0, 3.0)]);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        assert!(landscape.num_layers() >= 1);
    }

    #[test]
    fn test_landscape_distance_identical() {
        let dg = make_diagram(vec![(0.0, 2.0)]);
        let l1 = PersistenceLandscape::from_diagram(&dg).unwrap();
        let l2 = PersistenceLandscape::from_diagram(&dg).unwrap();
        let dist = landscape_distance(&l1, &l2, 2.0);
        assert!(dist < 0.5);
    }

    #[test]
    fn test_landscape_serialization() {
        let dg = make_diagram(vec![(0.0, 2.0)]);
        let landscape = PersistenceLandscape::from_diagram(&dg).unwrap();
        let json = serde_json::to_string(&landscape).unwrap();
        let l2: PersistenceLandscape = serde_json::from_str(&json).unwrap();
        assert_eq!(l2.num_layers(), landscape.num_layers());
    }
}
