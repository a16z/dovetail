CARGO ?= cargo

.PHONY: test test-prover test-one-thread clippy

# The tests require test-hooks as well as the prover feature. The prover always
# runs on Rayon; the one-thread pass checks that the proofs do not depend on the
# worker count.
test: test-prover test-one-thread clippy

test-prover:
	$(CARGO) test --locked --profile ci -p dovetail-hash --features prover,test-hooks

test-one-thread:
	RAYON_NUM_THREADS=1 $(CARGO) test --locked --profile ci -p dovetail-hash --features prover,test-hooks

clippy:
	$(CARGO) clippy --locked -p dovetail-hash --all-targets --features prover,test-hooks -- -D warnings
