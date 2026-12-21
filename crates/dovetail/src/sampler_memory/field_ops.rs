#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_protocol::claims::eq_table_lsb as eq_table;
pub(crate) use dovetail_protocol::sampler::field_ops::eq_point;
#[cfg(test)]
pub(crate) use dovetail_protocol::sampler::field_ops::{ext_i64, lt_point};
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::sampler_memory::scale_i64;
