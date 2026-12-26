//! Simplicial complexes: Vietoris-Rips, Čech, Alpha complexes, and Delaunay basics.

use crate::error::{fail, TdaError};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// A simplex represented as a sorted set of vertex indices.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Simplex(pub BTreeSet<usize>);

impl Simplex {
    pub fn new(vertices: impl IntoIterator<Item = usize>) -> Self {
        Simplex(vertices.into_iter().collect())
    }

    pub fn vertex(i: usize) -> Self {
        Simplex(BTreeSet::from([i]))
    }

    pub fn edge(i: usize, j: usize) -> Self {
        Simplex(BTreeSet::from([i, j]))
    }

    /// Dimension of the simplex (number of vertices - 1).
    pub fn dim(&self) -> usize {
        if self.0.is_empty() {
            0
        } else {
            self.0.len() - 1
        }
    }

    /// Vertices as a sorted vector.
    pub fn vertices(&self) -> Vec<usize> {
        self.0.iter().copied().collect()
    }

    /// All faces of codimension 1 (boundary simplices).
    pub fn faces(&self) -> Vec<Simplex> {
        if self.dim() == 0 {
            return vec![];
        }
        let verts: Vec<usize> = self.0.iter().copied().collect();
        (0..verts.len())
            .map(|i| {
                let mut face = self.0.clone();
                face.remove(&verts[i]);
                Simplex(face)
            })
            .collect()
    }

    /// Check if this simplex contains another as a face.
    pub fn contains_face(&self, other: &Simplex) -> bool {
        other.0.is_subset(&self.0)
    }
}

/// A simplicial complex: a set of simplices closed under taking faces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimplicialComplex {
    simplices: BTreeSet<Simplex>,
    n_vertices: usize,
}

impl SimplicialComplex {
    pub fn new() -> Self {
        SimplicialComplex {
            simplices: BTreeSet::new(),
            n_vertices: 0,
        }
    }

    /// The complex made of these simplices and all their faces.
    pub fn from_simplices(simplices: Vec<Simplex>) -> Result<Self, TdaError> {
        let mut complex = Self::new();
        for s in &simplices {
            complex.add_simplex(s)?;
        }
        Ok(complex)
    }

    /// Add a simplex and all its faces.
    pub fn add_simplex(&mut self, simplex: &Simplex) -> Result<(), TdaError> {
        if simplex.0.len() > MAX_VERTICES || simplex.0.contains(&usize::MAX) {
            return fail(format!(
                "a simplex may have at most {MAX_VERTICES} vertices"
            ));
        }
        let mut queue = vec![simplex.clone()];
        while let Some(current) = queue.pop() {
            if current.0.is_empty() || self.simplices.contains(&current) {
                continue;
            }
            if self.simplices.len() >= MAX_SIMPLICES {
                return fail(format!("more than {MAX_SIMPLICES} simplices"));
            }
            for &v in &current.0 {
                self.n_vertices = self.n_vertices.max(v + 1);
            }
            queue.extend(current.faces());
            self.simplices.insert(current);
        }
        Ok(())
    }

    pub fn simplices(&self) -> impl Iterator<Item = &Simplex> {
        self.simplices.iter()
    }

    pub fn simplices_of_dim(&self, dim: usize) -> Vec<&Simplex> {
        self.simplices.iter().filter(|s| s.dim() == dim).collect()
    }

    pub fn n_vertices(&self) -> usize {
        self.n_vertices
    }

    pub fn n_simplices(&self) -> usize {
        self.simplices.len()
    }

    pub fn contains(&self, simplex: &Simplex) -> bool {
        self.simplices.contains(simplex)
    }

    /// Euler characteristic: alternating sum of simplex counts by dimension.
    pub fn euler_characteristic(&self) -> i64 {
        let mut chi = 0i64;
        let max_dim = self.simplices.iter().map(|s| s.dim()).max().unwrap_or(0);
        for d in 0..=max_dim {
            let count = self.simplices_of_dim(d).len() as i64;
            if d % 2 == 0 {
                chi += count;
            } else {
                chi -= count;
            }
        }
        chi
    }

    /// Boundary matrix for dimension d: columns are d-simplices, rows are (d-1)-simplices.
    pub fn boundary_matrix(&self, dim: usize) -> DMatrix<i32> {
        let rows = match dim.checked_sub(1) {
            Some(below) => self.simplices_of_dim(below),
            None => Vec::new(),
        };
        let cols = self.simplices_of_dim(dim);
        let row_idx: HashMap<_, _> = rows
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).clone(), i))
            .collect();
        let mut mat = DMatrix::zeros(rows.len(), cols.len());
        for (j, col_simplex) in cols.iter().enumerate() {
            for face in col_simplex.faces() {
                if let Some(&i) = row_idx.get(&face) {
                    mat[(i, j)] ^= 1; // Z2 arithmetic
                }
            }
        }
        mat
    }
}

/// Largest number of simplices in a complex or filtration.
pub const MAX_SIMPLICES: usize = 100_000;
/// Largest number of vertices of one simplex.
pub const MAX_VERTICES: usize = 16;
/// Largest number of points.
pub const MAX_POINTS: usize = 2_000;

/// Refuse point clouds that are too large, of mixed dimension or not finite.
pub(crate) fn check_points(points: &[DVector<f64>]) -> Result<(), TdaError> {
    let dim = points.first().map_or(0, |p| p.len());
    if points.len() > MAX_POINTS {
        return fail(format!("more than {MAX_POINTS} points"));
    }
    if points
        .iter()
        .any(|p| p.len() != dim || p.iter().any(|x| !x.is_finite()))
    {
        return fail("points must be finite and of one dimension");
    }
    Ok(())
}

/// Distances between points of one dimension. A pair of different dimensions is NaN.
pub fn pairwise_distances(points: &[DVector<f64>]) -> DMatrix<f64> {
    let n = points.len();
    let mut dists = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = if points[i].len() == points[j].len() {
                (&points[i] - &points[j]).norm()
            } else {
                f64::NAN
            };
            dists[(i, j)] = d;
            dists[(j, i)] = d;
        }
    }
    dists
}

/// Grow the cliques of a graph one vertex at a time, up to `max_dim`. `keep`
/// is asked about each candidate; its faces have already been kept.
fn expand(
    n: usize,
    max_dim: usize,
    mut keep: impl FnMut(&[usize]) -> bool,
) -> Result<SimplicialComplex, TdaError> {
    if max_dim >= MAX_VERTICES {
        return fail(format!("max_dim must be below {MAX_VERTICES}"));
    }
    let mut complex = SimplicialComplex::new();
    let mut level: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        complex.add_simplex(&Simplex::vertex(i))?;
        level.push(vec![i]);
    }
    for _ in 1..=max_dim {
        let mut next = Vec::new();
        for s in &level {
            for v in s[s.len() - 1] + 1..n {
                let mut t = s.clone();
                t.push(v);
                let faces_in = Simplex::new(t.clone())
                    .faces()
                    .iter()
                    .all(|f| complex.contains(f));
                if faces_in && keep(&t) {
                    complex.add_simplex(&Simplex::new(t.clone()))?;
                    next.push(t);
                }
            }
        }
        level = next;
    }
    Ok(complex)
}

/// Vietoris-Rips complex: includes a simplex if all pairwise distances ≤ epsilon.
pub struct VietorisRips {
    points: Vec<DVector<f64>>,
    dists: DMatrix<f64>,
    epsilon: f64,
    max_dim: usize,
}

impl VietorisRips {
    pub fn new(points: Vec<DVector<f64>>, epsilon: f64, max_dim: usize) -> Self {
        let dists = pairwise_distances(&points);
        VietorisRips {
            points,
            dists,
            epsilon,
            max_dim,
        }
    }

    /// All simplices up to `max_dim` whose vertices are pairwise within `epsilon`.
    pub fn build(&self) -> Result<SimplicialComplex, TdaError> {
        check_points(&self.points)?;
        if !self.epsilon.is_finite() {
            return fail("epsilon must be finite");
        }
        // Every face is already in, so only the edges need to be measured.
        expand(self.points.len(), self.max_dim, |t| {
            t.len() > 2 || self.dists[(t[0], t[1])] <= self.epsilon
        })
    }

    /// Compute the distance matrix.
    pub fn distance_matrix(&self) -> &DMatrix<f64> {
        &self.dists
    }
}

/// Čech complex: includes a simplex if balls of radius epsilon around all vertices have non-empty intersection.
pub struct CechComplex {
    points: Vec<DVector<f64>>,
    epsilon: f64,
    max_dim: usize,
}

impl CechComplex {
    pub fn new(points: Vec<DVector<f64>>, epsilon: f64, max_dim: usize) -> Self {
        CechComplex {
            points,
            epsilon,
            max_dim,
        }
    }

    /// Build the Čech complex.
    /// For Čech, a simplex is included iff the intersection of balls of radius epsilon is non-empty.
    /// This is equivalent to checking if the minimal enclosing ball radius ≤ epsilon.
    /// All simplices up to `max_dim` whose balls of radius `epsilon` have a
    /// common point, that is, whose smallest enclosing ball has radius at most
    /// `epsilon`.
    pub fn build(&self) -> Result<SimplicialComplex, TdaError> {
        check_points(&self.points)?;
        if !self.epsilon.is_finite() || self.max_dim > 9 {
            return fail("epsilon must be finite and max_dim at most 9");
        }
        expand(self.points.len(), self.max_dim, |t| {
            enclosing_radius(&self.points, t) <= self.epsilon * (1.0 + 1e-12)
        })
    }
}

/// Radius of the smallest ball holding the points, by trying the circumcentre
/// of every subset of them.
fn enclosing_radius(points: &[DVector<f64>], ids: &[usize]) -> f64 {
    let far = |c: &DVector<f64>| {
        ids.iter()
            .map(|&i| (&points[i] - c).norm())
            .fold(0.0, f64::max)
    };
    let mut best = far(&points[ids[0]]);
    for mask in 1u32..(1 << ids.len()) {
        let sub: Vec<usize> = (0..ids.len())
            .filter(|k| mask >> k & 1 == 1)
            .map(|k| ids[k])
            .collect();
        let base = &points[sub[0]];
        let edges: Vec<DVector<f64>> = sub[1..].iter().map(|&i| &points[i] - base).collect();
        let m = edges.len();
        if m == 0 {
            continue;
        }
        let gram = DMatrix::from_fn(m, m, |i, j| edges[i].dot(&edges[j]));
        let rhs = DVector::from_fn(m, |i, _| 0.5 * gram[(i, i)]);
        let Some(weights) = gram.lu().solve(&rhs) else {
            continue;
        };
        let mut centre = base.clone();
        for (e, w) in edges.iter().zip(weights.iter()) {
            centre += e * *w;
        }
        let radius = far(&centre);
        if radius < best {
            best = radius;
        }
    }
    best
}

/// Alpha complex (Delaunay-based).
/// For simplicity, this implements a basic version using the Delaunay triangulation
/// and filtering by circumradius.
pub struct AlphaComplex {
    points: Vec<DVector<f64>>,
    alpha: f64,
}

impl AlphaComplex {
    pub fn new(points: Vec<DVector<f64>>, alpha: f64) -> Self {
        AlphaComplex { points, alpha }
    }

    /// Build alpha complex.
    /// This simplified version works for 2D points.
    /// The alpha complex of points in the plane: the parts of a Delaunay
    /// triangulation with an empty circle of radius at most `alpha`. Other
    /// dimensions and repeated points are not supported. At most 500 points.
    /// Where four or more points share a circle, one triangulation is chosen.
    pub fn build(&self) -> Result<SimplicialComplex, TdaError> {
        let pts = &self.points;
        check_points(pts)?;
        let n = pts.len();
        if !self.alpha.is_finite() || n > 500 || pts.iter().any(|p| p.len() != 2) {
            return fail("needs a finite alpha and at most 500 points in the plane");
        }
        let mut complex = SimplicialComplex::new();
        for i in 0..n {
            complex.add_simplex(&Simplex::vertex(i))?;
        }
        let at = |i: usize| (pts[i][0], pts[i][1]);
        // Twice the signed area of the triangle.
        let turn = |a: usize, b: usize, c: usize| {
            let (a, b, c) = (at(a), at(b), at(c));
            (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
        };
        let dist2 = |a: usize, b: usize| (pts[a].clone() - &pts[b]).norm_squared();
        let scale2 = (0..n).map(|i| dist2(0, i)).fold(0.0, f64::max);
        let tol = 1e-10 * scale2;

        // `adjacent[a][b]` for the edges of the triangulation.
        let mut adjacent = vec![vec![false; n]; n];
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let len2 = dist2(a, b);
                if len2 <= tol * 1e-6 {
                    return fail("repeated points");
                }
                // Circles through a and b have centre mid + t * normal; each
                // other point allows a half-line of t.
                let mid = (&pts[a] + &pts[b]) * 0.5;
                let (nx, ny) = (pts[a][1] - pts[b][1], pts[b][0] - pts[a][0]);
                let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
                let mut blocked = false;
                for p in (0..n).filter(|&p| p != a && p != b) {
                    let gap = (&pts[p] - &mid).norm_squared() - len2 / 4.0;
                    let side = 2.0 * ((pts[p][0] - mid[0]) * nx + (pts[p][1] - mid[1]) * ny);
                    if side.abs() <= tol {
                        blocked |= gap < -tol;
                    } else if side > 0.0 {
                        hi = hi.min(gap / side);
                    } else {
                        lo = lo.max(gap / side);
                    }
                }
                if blocked || (lo - hi) * len2 > tol {
                    continue;
                }
                // Of crossing Delaunay edges (cocircular points) keep the first.
                let crosses = edges.iter().any(|&(c, d)| {
                    turn(a, b, c) * turn(a, b, d) < 0.0 && turn(c, d, a) * turn(c, d, b) < 0.0
                });
                if crosses {
                    continue;
                }
                edges.push((a, b));
                adjacent[a][b] = true;
                let t = 0.0f64.clamp(lo.min(hi), hi.max(lo));
                let radius = (len2 / 4.0 + t * t * len2).sqrt();
                if radius <= self.alpha * (1.0 + 1e-12) {
                    complex.add_simplex(&Simplex::edge(a, b))?;
                }
            }
        }
        for &(a, b) in &edges {
            for c in b + 1..n {
                if !(adjacent[a][c] && adjacent[b][c]) || turn(a, b, c).abs() <= tol {
                    continue;
                }
                let ids = [a, b, c];
                let Some((centre, r2)) = circumcircle(pts, ids) else {
                    continue;
                };
                let empty = (0..n)
                    .filter(|p| !ids.contains(p))
                    .all(|p| (&pts[p] - &centre).norm_squared() >= r2 - tol);
                if empty && r2.sqrt() <= self.alpha * (1.0 + 1e-12) {
                    complex.add_simplex(&Simplex::new(ids))?;
                }
            }
        }
        Ok(complex)
    }
}

fn circumcircle(pts: &[DVector<f64>], ids: [usize; 3]) -> Option<(DVector<f64>, f64)> {
    let base = &pts[ids[0]];
    let u = &pts[ids[1]] - base;
    let v = &pts[ids[2]] - base;
    let d = 2.0 * (u[0] * v[1] - u[1] * v[0]);
    if d == 0.0 {
        return None;
    }
    let (uu, vv) = (u.norm_squared(), v.norm_squared());
    let x = (v[1] * uu - u[1] * vv) / d;
    let y = (u[0] * vv - v[0] * uu) / d;
    Some((
        DVector::from_vec(vec![base[0] + x, base[1] + y]),
        x * x + y * y,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simplex_construction() {
        let s = Simplex::new(vec![0, 1, 2]);
        assert_eq!(s.dim(), 2);
        assert_eq!(s.vertices(), vec![0, 1, 2]);
    }

    #[test]
    fn test_simplex_faces() {
        let s = Simplex::new(vec![0, 1, 2]);
        let faces = s.faces();
        assert_eq!(faces.len(), 3);
        assert!(faces.contains(&Simplex::new(vec![0, 1])));
        assert!(faces.contains(&Simplex::new(vec![0, 2])));
        assert!(faces.contains(&Simplex::new(vec![1, 2])));
    }

    #[test]
    fn test_simplicial_complex_from_simplices() {
        let tri = Simplex::new(vec![0, 1, 2]);
        let sc = SimplicialComplex::from_simplices(vec![tri]).unwrap();
        // Should contain 1 triangle + 3 edges + 3 vertices = 7
        assert_eq!(sc.n_simplices(), 7);
    }

    #[test]
    fn test_euler_characteristic_triangle() {
        let tri = Simplex::new(vec![0, 1, 2]);
        let sc = SimplicialComplex::from_simplices(vec![tri]).unwrap();
        // 3 vertices - 3 edges + 1 triangle = 1
        assert_eq!(sc.euler_characteristic(), 1);
    }

    #[test]
    fn test_vietoris_rips_3_points() {
        // Three points forming a triangle
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
        ];
        let vr = VietorisRips::new(points, 1.5, 2);
        let complex = vr.build().unwrap();
        // All pairwise distances <= sqrt(2) < 1.5, so we get the full triangle
        assert!(complex.contains(&Simplex::new(vec![0, 1, 2])));
    }

    #[test]
    fn test_vietoris_rips_small_epsilon() {
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![5.0, 0.0]),
        ];
        let vr = VietorisRips::new(points, 0.5, 2);
        let complex = vr.build().unwrap();
        // Only vertices, no edges (all distances > 0.5)
        assert!(!complex.contains(&Simplex::edge(0, 1)));
        assert!(!complex.contains(&Simplex::edge(0, 2)));
    }

    #[test]
    fn test_vietoris_rips_medium_epsilon() {
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![5.0, 0.0]),
        ];
        let vr = VietorisRips::new(points, 1.5, 2);
        let complex = vr.build().unwrap();
        // Only edge (0,1) with dist=1.0, not (1,2) with dist=4.0
        assert!(complex.contains(&Simplex::edge(0, 1)));
        assert!(!complex.contains(&Simplex::edge(1, 2)));
    }

    #[test]
    fn test_cech_complex() {
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
        ];
        let cech = CechComplex::new(points, 0.8, 2);
        let complex = cech.build().unwrap();
        // For the triangle with side 1 and sqrt(2), circumradius/2 ~ 0.707 < 0.8
        // So the triangle should be included
        assert!(complex.contains(&Simplex::edge(0, 1)));
    }

    #[test]
    fn test_alpha_complex() {
        let points = vec![
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
        ];
        let alpha = AlphaComplex::new(points, 2.0);
        let complex = alpha.build().unwrap();
        // With large alpha, should include the triangle
        assert!(complex.contains(&Simplex::edge(0, 1)));
    }

    #[test]
    fn test_boundary_matrix() {
        let tri = Simplex::new(vec![0, 1, 2]);
        let sc = SimplicialComplex::from_simplices(vec![tri]).unwrap();
        let bm = sc.boundary_matrix(2);
        // 3 edges, 1 triangle: should be 3x1
        assert_eq!(bm.nrows(), 3);
        assert_eq!(bm.ncols(), 1);
        // All entries should be 1
        assert_eq!(bm[(0, 0)], 1);
        assert_eq!(bm[(1, 0)], 1);
        assert_eq!(bm[(2, 0)], 1);
    }

    #[test]
    fn test_pairwise_distances() {
        let points = vec![
            DVector::from_vec(vec![0.0]),
            DVector::from_vec(vec![3.0]),
            DVector::from_vec(vec![4.0]),
        ];
        let d = pairwise_distances(&points);
        assert!((d[(0, 1)] - 3.0).abs() < 1e-10);
        assert!((d[(0, 2)] - 4.0).abs() < 1e-10);
        assert!((d[(1, 2)] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_simplex_contains_face() {
        let s = Simplex::new(vec![0, 1, 2]);
        let f = Simplex::new(vec![0, 1]);
        assert!(s.contains_face(&f));
        assert!(!f.contains_face(&s));
    }

    #[test]
    fn test_simplicial_complex_add_simplex() {
        let mut sc = SimplicialComplex::new();
        sc.add_simplex(&Simplex::new(vec![0, 1, 2])).unwrap();
        assert_eq!(sc.n_simplices(), 7); // 1 tri + 3 edges + 3 vertices
        assert_eq!(sc.n_vertices(), 3);
    }
}
