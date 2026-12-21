//! Address-piece layout parameters and column indexing for the read-write
//! memory check of `SampleInBall`.

use akita_error::AkitaError;
use dovetail_protocol::sampler::layout::{
    BYTE_BITS, COL_BYTE, COL_COUNTER, COL_PRODUCTS, COUNTER_BITS,
};

/// Maximum number of pieces supported for an 8-bit byte or 6-bit counter.
pub const MAX_PIECES: usize = 4;
/// Maximum number of product bits in one piece (width 3 has 4 products).
pub const MAX_PIECE_PRODUCTS: usize = 4;
/// Maximum total columns (`16 + 8 + 12 = 36` across supported layouts).
pub const MAX_TOTAL_COLUMNS: usize = 40;
/// Maximum Stage-2 sum-check degree across supported layouts.
pub const MAX_STAGE2_DEGREE: usize = 7;

/// One quadratic product-bit relation `product = left * right`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductRule {
    /// Column index of the committed product bit (in `COL_PRODUCTS..`).
    pub product: usize,
    /// Column index of the left factor bit.
    pub left: usize,
    /// Column index of the right factor bit.
    pub right: usize,
}

/// One contiguous bit piece of an address (draw byte or counter).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PieceSpec {
    /// First bit offset within the address (0 is LSB).
    pub bit_offset: usize,
    /// Width of the piece in bits (2 or 3).
    pub width: usize,
    /// First column index of the input bits for this piece.
    pub bit_col_start: usize,
    /// Column indices of the product bits (`1` for width 2, `4` for width 3).
    ///
    /// For width 2: `[p01, 0, 0, 0]`.
    /// For width 3: `[p01, p02, p12, p012]`.
    pub prod_cols: [usize; MAX_PIECE_PRODUCTS],
    /// Number of product bits in this piece (`2^width - width - 1`).
    pub num_prods: usize,
}

impl PieceSpec {
    /// Number of one-hot entries (`2^width`).
    #[must_use]
    pub const fn one_hot_len(&self) -> usize {
        1_usize << self.width
    }

    /// Column index of the product of all bits in this piece.
    #[must_use]
    pub const fn top_prod_col(&self) -> usize {
        self.prod_cols[self.num_prods - 1]
    }
}

/// Piece-wise one-hot address layout for the draw byte (8 bits) and counter (6 bits).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PieceLayout {
    byte_pieces: Vec<PieceSpec>,
    counter_pieces: Vec<PieceSpec>,
    product_rules: Vec<ProductRule>,
    /// Column index of `z_hi = b_6 * b_7`.
    z_hi_col: usize,
}

impl PieceLayout {
    /// Each two-bit mask group ends with an inactive-slot plane after the product columns.
    pub const TWO_BIT_MASK_STRIDE: usize =
        COL_PRODUCTS + dovetail_types::bit_table::layout::SAMPLER_PRODUCT_COLUMNS + 1;

    /// Layout `2+2+2+2` for the draw byte and `2+2+2` for the counter:
    /// 7 product bits per slot, 23 committed sampler columns, Stage-2 degree 7.
    #[must_use]
    pub fn two_bit() -> Self {
        Self::new(&[2, 2, 2, 2], &[2, 2, 2]).expect("fixed 2-bit piece layout is valid")
    }

    /// Layout `3+3+2` for the draw byte and `2+2+2` for the counter:
    /// 12 product bits per slot, 28 committed sampler columns, Stage-2 degree 6.
    #[must_use]
    pub fn three_three_two() -> Self {
        Self::new(&[3, 3, 2], &[2, 2, 2]).expect("fixed 3+3+2 piece layout is valid")
    }

    /// Construct a validated layout from piece widths (LSB to MSB).
    ///
    /// Every piece width must be 2 or 3. Byte widths must sum to 8 and counter
    /// widths must sum to 6. Because `z_hi = b_6 * b_7` must be a single
    /// committed product bit, the top byte piece must have width at least 2.
    pub fn new(byte_widths: &[usize], counter_widths: &[usize]) -> Result<Self, AkitaError> {
        if byte_widths.is_empty()
            || byte_widths.len() > MAX_PIECES
            || byte_widths.iter().sum::<usize>() != BYTE_BITS
            || byte_widths.iter().any(|&w| w != 2 && w != 3)
        {
            return Err(AkitaError::InvalidSetup(
                "byte piece widths must be 2 or 3 and sum to 8".into(),
            ));
        }
        if counter_widths.is_empty()
            || counter_widths.len() > MAX_PIECES
            || counter_widths.iter().sum::<usize>() != COUNTER_BITS
            || counter_widths.iter().any(|&w| w != 2 && w != 3)
        {
            return Err(AkitaError::InvalidSetup(
                "counter piece widths must be 2 or 3 and sum to 6".into(),
            ));
        }

        let mut next_prod_col = COL_PRODUCTS;
        let mut product_rules = Vec::new();
        let mut build_pieces = |widths: &[usize], base_bit_col: usize| -> Vec<PieceSpec> {
            let mut pieces = Vec::with_capacity(widths.len());
            let mut offset = 0;
            for &width in widths {
                let b0 = base_bit_col + offset;
                let mut prod_cols = [0; MAX_PIECE_PRODUCTS];
                let num_prods = if width == 2 {
                    let p01 = next_prod_col;
                    next_prod_col += 1;
                    prod_cols[0] = p01;
                    product_rules.push(ProductRule {
                        product: p01,
                        left: b0,
                        right: b0 + 1,
                    });
                    1
                } else {
                    let p01 = next_prod_col;
                    let p02 = next_prod_col + 1;
                    let p12 = next_prod_col + 2;
                    let p012 = next_prod_col + 3;
                    next_prod_col += 4;
                    prod_cols = [p01, p02, p12, p012];
                    product_rules.push(ProductRule {
                        product: p01,
                        left: b0,
                        right: b0 + 1,
                    });
                    product_rules.push(ProductRule {
                        product: p02,
                        left: b0,
                        right: b0 + 2,
                    });
                    product_rules.push(ProductRule {
                        product: p12,
                        left: b0 + 1,
                        right: b0 + 2,
                    });
                    product_rules.push(ProductRule {
                        product: p012,
                        left: p01,
                        right: b0 + 2,
                    });
                    4
                };
                pieces.push(PieceSpec {
                    bit_offset: offset,
                    width,
                    bit_col_start: b0,
                    prod_cols,
                    num_prods,
                });
                offset += width;
            }
            pieces
        };

        let byte_pieces = build_pieces(byte_widths, COL_BYTE);
        let counter_pieces = build_pieces(counter_widths, COL_COUNTER);

        // Locate the committed column for `z_hi = b_6 * b_7` inside the top byte piece.
        let top_byte = byte_pieces.last().expect("validated non-empty byte pieces");
        let z_hi_col = match top_byte.width {
            2 => top_byte.prod_cols[0], // bits (6, 7) -> p01
            3 => top_byte.prod_cols[2], // bits (5, 6, 7) -> p12
            _ => unreachable!(),
        };

        if next_prod_col > MAX_TOTAL_COLUMNS {
            return Err(AkitaError::InvalidSetup(
                "layout exceeds maximum supported column count".into(),
            ));
        }

        Ok(Self {
            byte_pieces,
            counter_pieces,
            product_rules,
            z_hi_col,
        })
    }

    /// Piece specifications of the draw byte.
    #[must_use]
    pub fn byte_pieces(&self) -> &[PieceSpec] {
        &self.byte_pieces
    }

    /// Piece specifications of the counter.
    #[must_use]
    pub fn counter_pieces(&self) -> &[PieceSpec] {
        &self.counter_pieces
    }

    /// All degree-3 product-bit zero-check rules (`prod = left * right`).
    #[must_use]
    pub fn product_rules(&self) -> &[ProductRule] {
        &self.product_rules
    }

    /// Number of product-bit columns per slot.
    #[must_use]
    pub fn num_products(&self) -> usize {
        self.product_rules.len()
    }

    /// Number of byte product-bit columns per slot.
    #[must_use]
    pub fn num_byte_products(&self) -> usize {
        self.byte_pieces.iter().map(|p| p.num_prods).sum()
    }

    /// Total bit columns read by Stage 2 (`16 + 8 + num_products`, including
    /// the 8 draw-byte bit columns from the hash source).
    #[must_use]
    pub fn total_columns(&self) -> usize {
        COL_PRODUCTS + self.num_products()
    }

    /// Column index of `z_hi = b_6 * b_7`.
    #[must_use]
    pub const fn z_hi_col(&self) -> usize {
        self.z_hi_col
    }

    /// Univariate round polynomial degree of the Stage-2 slot sum-check.
    ///
    /// Set by the memory term: `1 (weight) + 1 (acc) + max(c_b, c_i) + 1 (v or s-v)`.
    #[must_use]
    pub fn stage2_degree(&self) -> usize {
        self.byte_pieces.len().max(self.counter_pieces.len()) + 3
    }
}
