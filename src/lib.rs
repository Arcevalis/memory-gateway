//! SenSen library: configuration, SQLite store, retrieval, SSE capture,
//! hidden extraction, upstream probes, and the HTTP application.

pub mod app;
pub mod config;
pub mod consolidation;
pub mod extractor;
pub mod question_guard;
pub mod retrieval;
pub mod sse;
pub mod store;
pub mod upstream;
