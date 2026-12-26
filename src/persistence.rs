//! Persistent homology: filtration, barcode computation, persistence diagrams, Betti numbers.

use crate::complex::{check_points, pairwise_distances, Simplex, MAX_SIMPLICES, MAX_VERTICES};
use crate::error::{fail, TdaError};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A persistence pair: birth and death of a topological feature.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistencePair {
    pub dim: usize,
    pub birth: f64,
    pub death: f64,
}

impl PersistencePair {
    pub fn new(dim: usize, birth: f64, death: f64) -> Self {
        PersistencePair { dim, birth, death }
    }

    /// Persistence (lifetime) of this feature.
    pub fn persistence(&self) -> f64 {
        self.death - self.birth
    }

    /// Is this a essential feature (never dies)?
    pub fn is_essential(&self) -> bool {
        self.death == f64::INFINITY
    }

    /// Midpoint of the (birth, death) interval.
    pub fn midpoint(&self) -> f64 {
        (self.birth + self.death) / 2.0
    }
}

/// A persistence diagram: collection of persistence pairs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistenceDiagram {
    pub pairs: Vec<PersistencePair>,
}

impl PersistenceDiagram {
    pub fn new(pairs: Vec<PersistencePair>) -> Self {
        PersistenceDiagram { pairs }
    }

    pub fn pairs_of_dim(&self, dim: usize) -> Vec<&PersistencePair> {
        self.pairs.iter().filter(|p| p.dim == dim).collect()
    }

    /// Number of pairs.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Maximum persistence across all pairs.
    pub fn max_persistence(&self) -> f64 {
        self.pairs
            .iter()
            .map(|p| p.persistence())
            .fold(0.0f64, f64::max)
    }

    /// Total persistence (sum of all persistences).
    pub fn total_persistence(&self) -> f64 {
        self.pairs.iter().map(|p| p.persistence()).sum()
    }
}

/// A filtration of simplicial complexes indexed by parameter value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Filtration {
    /// (parameter_value, simplex) pairs, sorted by value then simplex.
    steps: Vec<(f64, Simplex)>,
}

impl Filtration {
    pub fn new() -> Self {
        Filtration { steps: Vec::new() }
    }

    pub fn add(&mut self, value: f64, simplex: Simplex) {
        self.steps.push((value, simplex));
    }

    /// Sort the filtration by value.
    pub fn sort(&mut self) {
        // Faces first: by value, then by dimension.
        self.steps.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.dim().cmp(&b.1.dim()))
                .then_with(|| a.1.cmp(&b.1))
        });
    }

    pub fn steps(&self) -> &[(f64, Simplex)] {
        &self.steps
    }

    /// The Vietoris-Rips filtration with simplices up to dimension
    /// `max_dim + 1`, which is what homology up to dimension `max_dim` needs.
    pub fn vietoris_rips_filtration(
        points: &[nalgebra::DVector<f64>],
        max_dim: usize,
    ) -> Result<Self, TdaError> {
        check_points(points)?;
        if max_dim + 1 >= MAX_VERTICES {
            return fail(format!("max_dim must be below {}", MAX_VERTICES - 1));
        }
        let dists = pairwise_distances(points);
        let n = points.len();
        // Count the simplices before making them.
        let mut count = 0usize;
        let mut of_size = 1usize;
        for k in 1..=(max_dim + 2).min(n) {
            of_size = of_size.saturating_mul(n - k + 1) / k;
            count = count.saturating_add(of_size);
        }
        if count > MAX_SIMPLICES {
            return fail(format!(
                "{n} points at this max_dim need more than {MAX_SIMPLICES} simplices"
            ));
        }
        let mut filt = Filtration::new();
        for size in 1..=(max_dim + 2).min(n) {
            for combo in (0..n).combinations(size) {
                let mut value = 0.0f64;
                for (i, &a) in combo.iter().enumerate() {
                    for &b in &combo[i + 1..] {
                        value = value.max(dists[(a, b)]);
                    }
                }
                filt.add(value, Simplex::new(combo));
            }
        }
        filt.sort();
        Ok(filt)
    }

    /// Persistence pairs over Z2, leaving out pairs that die when they are born.
    ///
    /// Each simplex needs all its faces, at values no larger than its own.
    pub fn compute_persistence(&self) -> Result<PersistenceDiagram, TdaError> {
        if self.steps.len() > MAX_SIMPLICES {
            return fail(format!("more than {MAX_SIMPLICES} simplices"));
        }
        if self
            .steps
            .iter()
            .any(|(v, s)| !v.is_finite() || s.0.is_empty() || s.0.len() > MAX_VERTICES)
        {
            return fail("values must be finite and simplices small and not empty");
        }
        let mut sorted = self.clone();
        sorted.sort();
        let steps = &sorted.steps;
        let n = steps.len();
        let mut index = HashMap::new();
        let mut columns: Vec<Vec<usize>> = Vec::with_capacity(n);
        // owner[r] is the reduced column whose lowest entry is r.
        let mut owner: Vec<Option<usize>> = vec![None; n];
        let mut pairs = Vec::new();
        for (j, (value, simplex)) in steps.iter().enumerate() {
            let mut column = Vec::new();
            for face in simplex.faces() {
                match index.get(&face) {
                    Some(&i) => column.push(i),
                    None => return fail("a face is missing or comes after its simplex"),
                }
            }
            if index.insert(simplex.clone(), j).is_some() {
                return fail("a simplex is listed twice");
            }
            column.sort_unstable();
            while let Some(&low) = column.last() {
                let Some(k) = owner[low] else {
                    owner[low] = Some(j);
                    let (birth, born) = &steps[low];
                    if value > birth {
                        pairs.push(PersistencePair::new(born.dim(), *birth, *value));
                    }
                    break;
                };
                column = symmetric_difference(&column, &columns[k]);
            }
            columns.push(column);
        }
        for (j, (birth, simplex)) in steps.iter().enumerate() {
            if columns[j].is_empty() && owner[j].is_none() {
                pairs.push(PersistencePair::new(simplex.dim(), *birth, f64::INFINITY));
            }
        }
        Ok(PersistenceDiagram::new(pairs))
    }
}

fn symmetric_difference(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut result = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            result.push(a[i]);
            i += 1;
        } else if a[i] > b[j] {
            result.push(b[j]);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    result.extend_from_slice(&a[i..]);
    result.extend_from_slice(&b[j..]);
    result
}

/// Persistent homology of the Vietoris-Rips filtration in dimensions 0 to `max_dim`.
pub fn compute_persistent_homology(
    points: &[nalgebra::DVector<f64>],
    max_dim: usize,
) -> Result<PersistenceDiagram, TdaError> {
    let filt = Filtration::vietoris_rips_filtration(points, max_dim)?;
    let mut diagram = filt.compute_persistence()?;
    diagram.pairs.retain(|p| p.dim <= max_dim);
    Ok(diagram)
}

/// Compute Betti numbers at a given filtration value.
pub fn betti_numbers(diagram: &PersistenceDiagram, epsilon: f64) -> Vec<usize> {
    // Dimensions at or past MAX_VERTICES cannot come from this crate and are not counted.
    let dims = diagram
        .pairs
        .iter()
        .map(|p| p.dim)
        .filter(|&d| d < MAX_VERTICES);
    let max_dim = dims.max().unwrap_or(0);
    let mut betti = vec![0usize; max_dim + 1];

    for pair in &diagram.pairs {
        if pair.birth <= epsilon && (pair.death > epsilon || pair.is_essential()) {
            if pair.dim < betti.len() {
                betti[pair.dim] += 1;
            }
        }
    }

    betti
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;

    #[test]
    fn test_persistence_pair() {
        let p = PersistencePair::new(1, 0.5, 2.0);
        assert!((p.persistence() - 1.5).abs() < 1e-10);
        assert!(!p.is_essential());
        assert!((p.midpoint() - 1.25).abs() < 1e-10);
    }

    #[test]
    fn test_persistence_essential() {
        let p = PersistencePair::new(0, 0.0, f64::INFINITY);
        assert!(p.is_essential());
        assert!(p.persistence().is_infinite());
    }

    #[test]
    fn test_persistence_diagram_properties() {
        let pairs = vec![
            PersistencePair::new(0, 0.0, 1.0),
            PersistencePair::new(0, 0.0, f64::INFINITY),
            PersistencePair::new(1, 0.5, 2.0),
        ];
        let dg = PersistenceDiagram::new(pairs);
        assert_eq!(dg.len(), 3);
        assert_eq!(dg.pairs_of_dim(0).len(), 2);
        assert_eq!(dg.pairs_of_dim(1).len(), 1);
        assert!(
            (dg.max_persistence() - f64::INFINITY).abs() < 1e-10
                || dg.max_persistence().is_infinite()
        );
    }

    #[test]
    fn test_total_persistence() {
        let pairs = vec![
            PersistencePair::new(0, 0.0, 1.0),
            PersistencePair::new(1, 0.5, 2.0),
        ];
        let dg = PersistenceDiagram::new(pairs);
        assert!((dg.total_persistence() - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_filtration_single_point() {
        let points = vec![DVector::from_vec(vec![0.0, 0.0])];
        let filt = Filtration::vietoris_rips_filtration(&points, 2).unwrap();
        let dg = filt.compute_persistence().unwrap();
        // One vertex → one essential H0 feature
        assert_eq!(dg.pairs.len(), 1);
        assert_eq!(dg.pairs[0].dim, 0);
        assert!(dg.pairs[0].is_essential());
    }

    #[test]
    fn test_filtration_two_points() {
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
        ];
        let filt = Filtration::vietoris_rips_filtration(&points, 1).unwrap();
        let dg = filt.compute_persistence().unwrap();
        // Two vertices, one edge → one H0 essential pair, one H0 born-and-dies
        assert!(dg.pairs.iter().any(|p| p.dim == 0 && p.is_essential()));
    }

    #[test]
    fn test_betti_numbers_single_point() {
        let points = vec![DVector::from_vec(vec![0.0, 0.0])];
        let dg = compute_persistent_homology(&points, 2).unwrap();
        let bn = betti_numbers(&dg, 0.0);
        assert_eq!(bn[0], 1); // One connected component
    }

    #[test]
    fn test_betti_numbers_triangle() {
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
        ];
        let dg = compute_persistent_homology(&points, 1).unwrap();
        // At large epsilon, should have beta0 >= 1
        let bn = betti_numbers(&dg, 2.0);
        assert!(bn[0] >= 1);
    }

    #[test]
    fn test_symmetric_difference() {
        let a = vec![0, 2, 4];
        let b = vec![1, 2, 3];
        let sd = symmetric_difference(&a, &b);
        assert_eq!(sd, vec![0, 1, 3, 4]);
    }

    #[test]
    fn test_symmetric_difference_empty() {
        let a = vec![1, 2, 3];
        let b = vec![1, 2, 3];
        let sd = symmetric_difference(&a, &b);
        assert!(sd.is_empty());
    }

    #[test]
    fn test_filtration_three_collinear() {
        let points = vec![
            DVector::from_vec(vec![0.0]),
            DVector::from_vec(vec![1.0]),
            DVector::from_vec(vec![2.0]),
        ];
        let dg = compute_persistent_homology(&points, 1).unwrap();
        // Three collinear points: H0 should have one essential feature
        let h0_essential = dg
            .pairs_of_dim(0)
            .iter()
            .filter(|p| p.is_essential())
            .count();
        assert_eq!(h0_essential, 1);
    }

    #[test]
    fn test_diagram_serialization() {
        let pairs = vec![
            PersistencePair::new(0, 0.0, 1.0),
            PersistencePair::new(1, 0.5, 3.0),
        ];
        let dg = PersistenceDiagram::new(pairs);
        let json = serde_json::to_string(&dg).unwrap();
        let dg2: PersistenceDiagram = serde_json::from_str(&json).unwrap();
        assert_eq!(dg2.pairs.len(), 2);
    }
}
