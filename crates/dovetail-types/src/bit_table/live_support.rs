//! Live module bounds and committed cell addresses for the linear claims.

use super::{layout::RING_COEFFICIENTS, set_roster::SetRoster};
use jolt_field::{Ext2, Prime64Offset59, Zero};

/// F1 stores each plane of each live module in its own slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F1Family {
    Response,
    Low,
    Sign,
    Hint,
    Tuple,
}

impl SetRoster {
    /// Number of modules contributing to this F1 claim.
    pub const fn f1_modules(&self, family: F1Family) -> usize {
        match family {
            F1Family::Response => self.l,
            F1Family::Low | F1Family::Sign | F1Family::Hint | F1Family::Tuple => self.k,
        }
    }

    /// Number of planes in one module of this F1 claim.
    pub const fn f1_planes(&self, family: F1Family) -> usize {
        match family {
            F1Family::Response => self.response_planes,
            F1Family::Low => self.low_planes,
            F1Family::Sign | F1Family::Hint | F1Family::Tuple => 1,
        }
    }

    /// F1 slice used in claims.rs:184-209, 499-511 and 679-689.
    ///
    /// # Panics
    /// Panics if the module or plane is outside this family.
    pub const fn f1_slice(&self, family: F1Family, module: usize, plane: usize) -> usize {
        let planes = self.f1_planes(family);
        assert!(module < self.f1_modules(family) && plane < planes);
        let base = match family {
            F1Family::Response => self.response,
            F1Family::Low => self.low,
            F1Family::Sign => self.sign,
            F1Family::Hint => self.hint,
            F1Family::Tuple => self.wrap,
        };
        base + module * planes + plane
    }

    /// Number of modules contributing packed high bits to F2.
    pub const fn f2_modules(&self) -> usize {
        self.k
    }

    /// F2 packs planes within coefficients. Return the slice and bit within it
    /// as in claims.rs:213-221, 514-522 and 699-709.
    ///
    /// # Panics
    /// Panics if the module, coefficient or high-bit plane is outside F2.
    pub const fn f2_cell(&self, module: usize, coefficient: usize, plane: usize) -> (usize, usize) {
        assert!(module < self.f2_modules());
        assert!(coefficient < RING_COEFFICIENTS && plane < self.high_planes);
        let bit = (module * RING_COEFFICIENTS + coefficient) * self.high_planes + plane;
        (self.hash + bit / RING_COEFFICIENTS, bit % RING_COEFFICIENTS)
    }

    /// Membership in the late quotient and residue pair.
    pub const fn is_late(&self, slice: usize) -> bool {
        slice == self.quotient || slice == self.residue
    }

    /// Return (response mass, row mass) for affine shifts over live modules.
    /// Both prefixes retain the original equality weights of the padded cube.
    ///
    /// # Panics
    /// Panics if the table length differs from the padded module count or a
    /// live count exceeds that length.
    pub fn live_module_masses(
        &self,
        eq: &[Ext2<Prime64Offset59>],
    ) -> (Ext2<Prime64Offset59>, Ext2<Prime64Offset59>) {
        assert_eq!(eq.len(), self.padded_blocks);
        let mass = |count: usize| {
            eq[..count]
                .iter()
                .fold(Ext2::<Prime64Offset59>::zero(), |sum, &v| sum + v)
        };
        (mass(self.l), mass(self.k))
    }
}
