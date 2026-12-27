# tda-rs

> Find the shape of your data.

Topological Data Analysis in Rust — persistent homology, simplicial complexes, Mapper algorithm, persistence landscapes, Betti curves, bottleneck and Wasserstein distances, bootstrap confidence.

## Quick Start

```rust
use tda_rs::*;
use nalgebra::DVector;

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
    println!("H{}: born {:.3}, died {:.3} (persistence {:.3})",
        pair.dim, pair.birth, pair.death, pair.persistence());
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
```

## What's Inside

| Module | Description |
|--------|-------------|
| `complex` | Vietoris-Rips and Čech complexes; alpha complexes of points in the plane |
| `persistence` | Persistent homology of the Vietoris-Rips filtration via matrix reduction over Z₂ |
| `distance` | Bottleneck and Wasserstein distances between diagrams |
| `landscape` | Persistence landscapes with Lᵖ norms and integration |
| `mapper` | Mapper algorithm for topological simplification |
| `nerve` | The nerve of a cover (the conditions of the nerve theorem are not checked) |
| `statistics` | Bootstrap resampling and an estimated confidence band |

## Install

```toml
[dependencies]
tda-rs = "0.2"
nalgebra = "0.33"
```

## Limits

Persistent homology grows quickly with the number of points. Sizes are capped and
a larger request is an error: 100,000 simplices (about 80 points for H1), 500
points for an alpha complex, 1,000 diagram points for a distance, 200 pairs for a
landscape. In `compute_persistent_homology(points, d)`, `d` is the highest
homology dimension. Distances compare points of the same dimension only.

## Links

- API docs: https://docs.rs/tda-rs
- crates.io: https://crates.io/crates/tda-rs

## License

MIT
