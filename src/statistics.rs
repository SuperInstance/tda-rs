//! Statistical TDA: bootstrap for persistence diagrams, confidence sets.

use crate::distance::bottleneck_distance;
use crate::error::{fail, TdaError};
use crate::persistence::{compute_persistent_homology, PersistenceDiagram};
use nalgebra::DVector;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Result of a bootstrap persistence analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapResult {
    /// Bootstrap persistence diagrams.
    pub diagrams: Vec<PersistenceDiagram>,
    /// Mean bottleneck distance from bootstrap to original.
    pub mean_bottleneck: f64,
    /// Standard deviation of bottleneck distances.
    pub std_bottleneck: f64,
    /// Confidence band (mean + alpha * std for given confidence level).
    pub confidence_band: f64,
}

/// Perform bootstrap resampling for persistence diagram stability.
/// Bottleneck distances between the diagram of the points and the diagrams of
/// `n_bootstrap` resamples of them. `confidence_band` is the
/// `confidence_level` quantile of those distances. It is a bootstrap estimate,
/// not a guaranteed confidence bound.
pub fn bootstrap_persistence(
    points: &[DVector<f64>],
    n_bootstrap: usize,
    max_dim: usize,
    confidence_level: f64,
) -> Result<BootstrapResult, TdaError> {
    if points.is_empty()
        || !(1..=10_000).contains(&n_bootstrap)
        || !(confidence_level > 0.0 && confidence_level < 1.0)
    {
        return fail("need points, 1..=10000 resamples and a level between 0 and 1");
    }
    let original_dg = compute_persistent_homology(points, max_dim)?;
    let mut rng = rand::thread_rng();
    let n = points.len();

    let mut bootstrap_diagrams: Vec<PersistenceDiagram> = Vec::new();
    let mut distances: Vec<f64> = Vec::new();

    for _ in 0..n_bootstrap {
        let sample: Vec<DVector<f64>> = (0..n)
            .map(|_| points[rng.gen_range(0..n)].clone())
            .collect();
        let dg = compute_persistent_homology(&sample, max_dim)?;
        let dist = bottleneck_distance(&original_dg, &dg);
        if dist.is_nan() {
            return fail("diagrams are too large to compare");
        }
        bootstrap_diagrams.push(dg);
        distances.push(dist);
    }

    let mean = distances.iter().sum::<f64>() / distances.len() as f64;
    let variance =
        distances.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / distances.len() as f64;
    distances.sort_by(f64::total_cmp);
    let rank = (confidence_level * distances.len() as f64).ceil() as usize;

    Ok(BootstrapResult {
        diagrams: bootstrap_diagrams,
        mean_bottleneck: mean,
        std_bottleneck: variance.sqrt(),
        confidence_band: distances[rank.clamp(1, distances.len()) - 1],
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceSet {
    /// The center persistence diagram.
    pub center: PersistenceDiagram,
    /// The radius (bottleneck distance).
    pub radius: f64,
    /// The confidence level.
    pub level: f64,
}

impl ConfidenceSet {
    /// Check if a persistence diagram falls within this confidence set.
    pub fn contains(&self, diagram: &PersistenceDiagram) -> bool {
        bottleneck_distance(&self.center, diagram) <= self.radius
    }
}

/// Compute a confidence set for a persistence diagram.
pub fn confidence_set(
    points: &[DVector<f64>],
    max_dim: usize,
    confidence_level: f64,
    n_bootstrap: usize,
) -> Result<ConfidenceSet, TdaError> {
    let result = bootstrap_persistence(points, n_bootstrap, max_dim, confidence_level)?;
    Ok(ConfidenceSet {
        center: compute_persistent_homology(points, max_dim)?,
        radius: result.confidence_band,
        level: confidence_level,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bootstrap_persistence_basic() {
        let points: Vec<DVector<f64>> = (0..4)
            .map(|i| DVector::from_vec(vec![i as f64, 0.0]))
            .collect();
        let result = bootstrap_persistence(&points, 2, 1, 0.95).unwrap();
        assert_eq!(result.diagrams.len(), 2);
        assert!(result.mean_bottleneck >= 0.0);
        assert!(result.confidence_band >= result.mean_bottleneck);
    }

    #[test]
    fn test_bootstrap_single_point() {
        let points = vec![DVector::from_vec(vec![0.0, 0.0])];
        let result = bootstrap_persistence(&points, 3, 1, 0.95).unwrap();
        // All bootstraps are the same point
        assert_eq!(result.diagrams.len(), 3);
    }

    #[test]
    fn test_confidence_set() {
        let points: Vec<DVector<f64>> = (0..4)
            .map(|i| DVector::from_vec(vec![i as f64, 0.0]))
            .collect();
        let cs = confidence_set(&points, 1, 0.95, 2).unwrap();
        assert!(cs.radius >= 0.0);
        assert!((cs.level - 0.95).abs() < 1e-10);
        // The original diagram should be in its own confidence set
        let original_dg = compute_persistent_homology(&points, 1).unwrap();
        assert!(cs.contains(&original_dg));
    }

    #[test]
    fn test_bootstrap_result_serialization() {
        let result = BootstrapResult {
            diagrams: vec![],
            mean_bottleneck: 0.5,
            std_bottleneck: 0.1,
            confidence_band: 0.7,
        };
        let json = serde_json::to_string(&result).unwrap();
        let r2: BootstrapResult = serde_json::from_str(&json).unwrap();
        assert!((r2.mean_bottleneck - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_confidence_set_serialization() {
        let cs = ConfidenceSet {
            center: PersistenceDiagram::new(vec![]),
            radius: 1.0,
            level: 0.95,
        };
        let json = serde_json::to_string(&cs).unwrap();
        let cs2: ConfidenceSet = serde_json::from_str(&json).unwrap();
        assert!((cs2.radius - 1.0).abs() < 1e-10);
    }
}
