fn main() {
    use nalgebra::DVector;
    use tda_rs::*;

    // Point cloud
    let points: Vec<DVector<f64>> = vec![
        DVector::from_vec(vec![0.0, 0.0]),
        DVector::from_vec(vec![1.0, 0.0]),
        DVector::from_vec(vec![0.0, 1.0]),
        DVector::from_vec(vec![1.0, 1.0]),
    ];

    // Compute persistent homology (Vietoris-Rips filtration)
    let diagram = persistence::compute_persistent_homology(&points, 1).unwrap();

    // Read off topological features
    for pair in &diagram.pairs {
        println!(
            "H{}: born {:.3}, died {:.3} (persistence {:.3})",
            pair.dim,
            pair.birth,
            pair.death,
            pair.persistence()
        );
    }

    // Betti numbers at a given scale
    let betti = persistence::betti_numbers(&diagram, 1.0);
    println!("Betti numbers at ε=1.0: {:?}", betti);

    // Persistence landscape
    let landscape = landscape::PersistenceLandscape::from_diagram(&diagram).unwrap();
    println!("Landscape layers: {}", landscape.num_layers());

    // Compare two datasets
    let d2 = persistence::compute_persistent_homology(&points, 1).unwrap();
    let dist = distance::bottleneck_distance(&diagram, &d2);
    println!("Bottleneck distance: {:.3}", dist);
}
