use nalgebra::DVector;
use tda_rs::*;

fn pts(v: &[(f64, f64)]) -> Vec<DVector<f64>> {
    v.iter()
        .map(|&(x, y)| DVector::from_vec(vec![x, y]))
        .collect()
}
const SQUARE: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

fn dg(p: &[(f64, f64)]) -> PersistenceDiagram {
    PersistenceDiagram::new(
        p.iter()
            .map(|&(b, d)| PersistencePair::new(1, b, d))
            .collect(),
    )
}

#[test]
fn a_filled_square_has_no_holes() {
    for max_dim in [2, 3] {
        let d = compute_persistent_homology(&pts(&SQUARE), max_dim).unwrap();
        let b = betti_numbers(&d, 10.0);
        assert_eq!(b[0], 1, "{b:?}");
        assert!(b[1..].iter().all(|&x| x == 0), "{b:?}");
    }
}

#[test]
fn wasserstein_raises_the_ground_distance() {
    let w = wasserstein_distance(&dg(&[(0.0, 10.0)]), &dg(&[(0.0, 14.0)]), 2.0);
    assert!((w - 4.0).abs() < 1e-9, "{w}");
}

#[test]
fn bottleneck_counts_missing_essential_classes() {
    let one = dg(&[(0.0, f64::INFINITY)]);
    let five = dg(&[(0.0, f64::INFINITY); 5]);
    assert_eq!(bottleneck_distance(&one, &five), f64::INFINITY);
}

#[test]
fn a_far_point_is_not_stranded_by_the_matching() {
    // The far point takes the only partner; the near one goes to the diagonal.
    let a = dg(&[(4.0, 6.0), (0.0, 10.0)]);
    let got = bottleneck_distance(&a, &dg(&[(4.5, 6.5)]));
    assert!((got - 4.5).abs() < 1e-9, "{got}");
}

#[test]
fn second_landscape_is_sampled_where_tents_cross() {
    let l = PersistenceLandscape::from_diagram(&dg(&[(0.0, 4.0), (1.0, 5.0)])).unwrap();
    assert!(
        (l.evaluate(1, 2.5) - 1.5).abs() < 1e-9,
        "{}",
        l.evaluate(1, 2.5)
    );
}

#[test]
fn mapper_of_a_line_is_a_chain() {
    let p: Vec<_> = (0..100)
        .map(|i| DVector::from_vec(vec![i as f64, 0.0]))
        .collect();
    let g = Mapper::new(Default::default()).run(&p, |x| x[0]).unwrap();
    assert!(
        g.n_nodes() >= 10 && g.is_connected(),
        "{} {}",
        g.n_nodes(),
        g.n_edges()
    );
}

#[test]
fn cech_needs_a_common_point() {
    // Equilateral side 2: the three balls of radius 1.05 meet pairwise only.
    let p = pts(&[(0.0, 0.0), (2.0, 0.0), (1.0, 3f64.sqrt())]);
    let c = CechComplex::new(p, 1.05, 2).build().unwrap();
    assert_eq!(c.simplices_of_dim(2).len(), 0);
}

#[test]
fn alpha_complex_of_a_square_has_two_triangles() {
    let c = AlphaComplex::new(pts(&SQUARE), 1.0).build().unwrap();
    assert_eq!(
        (c.simplices_of_dim(1).len(), c.simplices_of_dim(2).len()),
        (5, 2)
    );
}
