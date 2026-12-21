use super::{Arc, SamplerTables};
use crate::batch_layout::Column;

impl SamplerTables {
    /// Change one derivation cell, leaving all other source cells untouched.
    /// The caller attaches it to the batch.
    ///
    /// # Panics
    ///
    /// Panics outside a rejection scope, for another column than the two
    /// sampler columns, for the value the cell holds, and for a value that
    /// does not fit the 16 bits of a cell.
    pub fn rejection_cell(&mut self, column: Column, cell: usize, value: i64) {
        assert!(dovetail_proof::rejection::active());
        let value = i16::try_from(value).expect("a rejection value of a sampler cell fits 16 bits");
        let table = match column {
            Column::SamplerA => &mut self.a,
            Column::SamplerB => &mut self.b,
            _ => panic!("sampler source required"),
        };
        assert_ne!(table[cell], value);
        Arc::make_mut(table)[cell] = value;
    }
}
