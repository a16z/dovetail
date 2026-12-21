use super::ParamSet;

pub(crate) struct PreparedRowsFor<P: ParamSet> {
    marker: core::marker::PhantomData<P>,
    a: Vec<i16>,
    b: Vec<i16>,
    words: Vec<u64>,
}

impl<P: ParamSet> PreparedRowsFor<P> {
    pub(crate) fn a(&self) -> &[i16] {
        &self.a
    }

    pub(crate) fn b(&self) -> &[i16] {
        &self.b
    }

    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    pub(crate) fn new() -> Self {
        Self::with_sign_flip(false)
    }

    pub(crate) fn with_sign_flip(flip: bool) -> Self {
        let tau = P::TAU;
        let mut a = vec![0; 4096];
        let mut b = vec![0; 4096];
        let mut words = Vec::new();
        for record in 0..2 {
            let base = 2048 * record;
            let mut memory = [0_i16; 256];
            let mut step = 0;
            for s in 0..264 {
                let active = step < tau;
                let accept = if record == 0 {
                    s < tau
                } else {
                    s < tau - 4 || matches!(s, 255 | 256 | 262 | 263)
                };
                let byte: u8 = match (accept, active, record) {
                    (true, _, 0) => 13,
                    (true, _, _) => 193,
                    (false, true, _) => 255,
                    (false, false, _) => 166,
                };
                let counter = if active { tau - 1 - step } else { 63 };
                let counter = u8::try_from(counter).expect("six-bit counter or sentinel 63");
                let slack = if active && byte >= 192 {
                    (255 - byte).wrapping_sub(counter) & 63
                } else {
                    0
                };
                let mut word = u64::from(counter)
                    | (u64::from(accept) << 6)
                    | (u64::from(slack) << 10)
                    | (u64::from(byte) << 16)
                    | (u64::from(!active) << 62)
                    | (1_u64 << 63);
                for pair in 0..4 {
                    word |= u64::from(((byte >> (2 * pair)) & 3) == 3) << (24 + pair);
                }
                for pair in 0..3 {
                    word |= u64::from(((counter >> (2 * pair)) & 3) == 3) << (28 + pair);
                }
                a[base + 512 + s] = i16::from(accept);
                a[base + 1536 + s] = i16::from(byte);
                if accept {
                    let neg = ((step + record) & 1 != 0) ^ flip;
                    let old = memory[usize::from(byte)];
                    b[base + step] = i16::from(neg);
                    b[base + 64 + step] = old + 1;
                    b[base + 192 + step] = i16::from(byte);
                    word |= (u64::from(old == 1) << 7)
                        | (u64::from(old == -1) << 8)
                        | (u64::from(neg) << 9);
                    memory[usize::from(255 - counter)] = old;
                    memory[usize::from(byte)] = if neg { -1 } else { 1 };
                    step += 1;
                }
                words.push(word);
            }
            assert_eq!(step, tau);
            for (dst, value) in a[base..base + 256].iter_mut().zip(memory) {
                *dst = value + 1;
            }
        }
        let rows = Self {
            marker: core::marker::PhantomData,
            a,
            b,
            words,
        };
        assert_eq!(rows.words().len(), 2 * P::LIVE_DRAWS);
        rows
    }
}
