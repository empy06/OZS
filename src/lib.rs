//! Open Zombie Sandbox (OZS): a multi-city top-down zombie outbreak sim.
//!
//! Layout follows the architecture spec:
//! 1. [`agents`]  – flat SoA agent arrays; [`sim::Sim::advance`] runs a fixed-timestep accumulator.
//! 2. [`grid`]    – uniform spatial grid (counting sort) for separation / bite / sense queries.
//! 3. [`flow`]    – integration + vector flow fields (hunt, threat, evacuation) per live city.
//! 4. [`lod`]     – district density buckets for dormant cities; hydrate / dehydrate.
//! 5. [`macro_graph`] – highways between cities, transit packets, breach events.
//!
//! Rendering ([`render`]) writes palette *slot* indices into a low-res buffer, then maps
//! slots to colours once, so 4-bit and 2-bit palettes swap without touching sprite data.

pub mod agents;
pub mod buildings;
mod citygen;
pub mod flow;
pub mod font;
pub mod grid;
pub mod lod;
pub mod macro_graph;
pub mod palette;
pub mod render;
pub mod rng;
pub mod sim;
pub mod sprites;
pub mod world;
