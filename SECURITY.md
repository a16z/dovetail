# Security policy

Dovetail is a research implementation and has not passed production acceptance.

This policy covers the ML-DSA native implementation, aggregate prover and
verifier, hash relation, arithmetic reductions, bit-test and Keccak chain
components, fixtures, and their dependencies. Native and aggregate code covers
ML-DSA-44, ML-DSA-65, and ML-DSA-87. Component tests and conditional reduction
bounds do not establish complete aggregate security or production acceptance,
and no security level in bits is claimed for the protocol format.

## Report a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/a16z/dovetail/security/advisories/new)
through **Security → Report a vulnerability** on the repository.
If that is unavailable, email the maintainers privately rather than opening
public issues or discussions:

- Quang Dao <[qvd@andrew.cmu.edu](mailto:qvd@andrew.cmu.edu)>
- Alberto Centelles <[ac2922@ic.ac.uk](mailto:ac2922@ic.ac.uk)>
- Michael Zhu <[mzhu@a16z.com](mailto:mzhu@a16z.com)>

Include the affected commit, component, parameter set (ML-DSA-44, ML-DSA-65,
or ML-DSA-87), enabled features, reproduction steps or a reproducer, expected
and observed outcomes, and the potential impact.
