//! # tda-rs
//!
//! Topological data analysis (TDA) — extracting shape from data.
//!
//! Provides simplicial complexes, persistent homology, Betti numbers,
//! bottleneck/Wasserstein distances, persistence landscapes, the Mapper algorithm,
//! nerve theorem verification, and statistical TDA.

#![deny(unsafe_code)]
#![allow(
    clippy::needless_range_loop,
    clippy::redundant_closure,
    clippy::while_let_loop,
    clippy::collapsible_if,
    clippy::ptr_arg,
    clippy::new_without_default
)]

mod error;
pub use error::TdaError;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

pub mod complex;
pub mod distance;
pub mod landscape;
pub mod mapper;
pub mod nerve;
pub mod persistence;
pub mod statistics;

pub use complex::{AlphaComplex, CechComplex, Simplex, SimplicialComplex, VietorisRips};
pub use distance::{bottleneck_distance, wasserstein_distance};
pub use landscape::{landscape_distance, PersistenceLandscape};
pub use mapper::{Mapper, MapperGraph};
pub use nerve::{nerve_of_cover, Cover, NerveVerification};
pub use persistence::{
    betti_numbers, compute_persistent_homology, Filtration, PersistenceDiagram, PersistencePair,
};
pub use statistics::{bootstrap_persistence, confidence_set};
