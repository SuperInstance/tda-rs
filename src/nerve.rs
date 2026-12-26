//! Nerve theorem verification.

use crate::complex::{Simplex, SimplicialComplex};
use crate::error::TdaError;
use crate::mapper::MapperGraph;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A cover of a set: a collection of subsets whose union is the whole set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cover {
    /// Each set is a list of point indices.
    pub sets: Vec<Vec<usize>>,
    /// Total number of points.
    pub n_points: usize,
}

impl Cover {
    pub fn new(sets: Vec<Vec<usize>>, n_points: usize) -> Self {
        Cover { sets, n_points }
    }

    /// Check if the cover actually covers all points.
    pub fn is_valid(&self) -> bool {
        let mut covered: BTreeSet<usize> = BTreeSet::new();
        for set in &self.sets {
            for &p in set {
                covered.insert(p);
            }
        }
        (0..self.n_points).all(|i| covered.contains(&i))
    }

    /// The nerve: one vertex per set, and a simplex for every group of sets that
    /// share a point. An error if a point is in more than `MAX_VERTICES` sets.
    pub fn nerve(&self) -> Result<SimplicialComplex, TdaError> {
        let mut holding: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for (i, set) in self.sets.iter().enumerate() {
            for &p in set {
                holding.entry(p).or_default().insert(i);
            }
        }
        let mut complex = SimplicialComplex::new();
        for sets in holding.into_values() {
            complex.add_simplex(&Simplex(sets))?;
        }
        Ok(complex)
    }
}

/// The nerve of a cover, with whether the sets cover all the points. It does not
/// check that intersections are contractible, which the nerve theorem needs;
/// `contractibility_assumed` says so.
pub fn nerve_of_cover(cover: &Cover) -> Result<NerveVerification, TdaError> {
    Ok(NerveVerification {
        nerve: cover.nerve()?,
        cover_is_valid: cover.is_valid(),
        contractibility_assumed: true,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NerveVerification {
    pub nerve: SimplicialComplex,
    pub cover_is_valid: bool,
    pub contractibility_assumed: bool,
}

pub fn mapper_graph_to_cover(graph: &MapperGraph, n_points: usize) -> Cover {
    Cover::new(
        graph.nodes.iter().map(|n| n.points.clone()).collect(),
        n_points,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cover_valid() {
        let cover = Cover::new(vec![vec![0, 1], vec![1, 2], vec![2, 3]], 4);
        assert!(cover.is_valid());
    }

    #[test]
    fn test_cover_invalid() {
        let cover = Cover::new(vec![vec![0, 1], vec![1, 2]], 4);
        assert!(!cover.is_valid());
    }

    #[test]
    fn test_nerve_basic() {
        let cover = Cover::new(vec![vec![0, 1], vec![1, 2]], 3);
        let nerve = cover.nerve().unwrap();
        // Sets 0 and 1 share point 1, so there's an edge
        assert!(nerve.contains(&Simplex::edge(0, 1)));
    }

    #[test]
    fn test_nerve_disjoint() {
        let cover = Cover::new(vec![vec![0], vec![1]], 2);
        let nerve = cover.nerve().unwrap();
        // Sets are disjoint, no edge
        assert!(!nerve.contains(&Simplex::edge(0, 1)));
    }

    #[test]
    fn test_nerve_triple_overlap() {
        let cover = Cover::new(vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]], 3);
        let nerve = cover.nerve().unwrap();
        // All three sets overlap, so we get a triangle
        assert!(nerve.contains(&Simplex::new(vec![0, 1, 2])));
    }

    #[test]
    fn test_nerve_of_cover() {
        let cover = Cover::new(vec![vec![0, 1], vec![1, 2], vec![0, 2]], 3);
        let verification = nerve_of_cover(&cover).unwrap();
        assert!(verification.cover_is_valid);
        assert!(verification.contractibility_assumed);
        assert!(verification.nerve.n_simplices() > 0);
    }

    #[test]
    fn test_mapper_to_cover() {
        use crate::mapper::{MapperEdge, MapperNode};
        let graph = MapperGraph {
            nodes: vec![
                MapperNode {
                    id: 0,
                    points: vec![0, 1],
                    cluster_center: vec![0.0],
                },
                MapperNode {
                    id: 1,
                    points: vec![1, 2],
                    cluster_center: vec![1.0],
                },
            ],
            edges: vec![MapperEdge {
                source: 0,
                target: 1,
            }],
        };
        let cover = mapper_graph_to_cover(&graph, 3);
        assert!(cover.is_valid());
        let nerve = cover.nerve().unwrap();
        // Sets share point 1, so there's an edge
        assert!(nerve.contains(&Simplex::edge(0, 1)));
    }

    #[test]
    fn test_nerve_empty_cover() {
        let cover = Cover::new(vec![], 0);
        let nerve = cover.nerve().unwrap();
        assert_eq!(nerve.n_simplices(), 0);
    }

    #[test]
    fn test_nerve_single_set() {
        let cover = Cover::new(vec![vec![0, 1, 2]], 3);
        let nerve = cover.nerve().unwrap();
        assert!(nerve.contains(&Simplex::vertex(0)));
        assert_eq!(nerve.simplices_of_dim(1).len(), 0);
    }
}
