use super::{MANIFEST_DOMAIN, MANIFEST_SET_TAG};
use crate::mldsa::aggregate::AggregateSize;

#[test]
fn manifest_domain_matches_the_module_and_separates_sets() {
    let domains: [(u8, &[u8; 27]); 3] = [
        (44, b"dovetail/mldsa44/profile/v1"),
        (65, b"dovetail/mldsa65/profile/v1"),
        (87, b"dovetail/mldsa87/profile/v1"),
    ];
    use crate::mldsa::{mldsa44, mldsa65, mldsa87};
    assert_eq!(
        [
            mldsa44::protocol::MANIFEST_SET_TAG,
            mldsa65::protocol::MANIFEST_SET_TAG,
            mldsa87::protocol::MANIFEST_SET_TAG,
        ],
        [44, 65, 87]
    );
    assert!(domains.contains(&(MANIFEST_SET_TAG, MANIFEST_DOMAIN)));
    assert_ne!(domains[0].1, domains[1].1);
    assert_ne!(domains[0].1, domains[2].1);
    assert_ne!(domains[1].1, domains[2].1);
}

#[test]
fn loaded_manifest_matches_only_its_sets_digest() {
    use sha2::{Digest, Sha256};

    assert_eq!(super::installed_sizes(), AggregateSize::RECORD_COUNTS);
    let mut digests = std::collections::BTreeSet::new();
    for &records in super::installed_sizes() {
        let profile = super::ProofProfile::load(records).expect("embedded profile");
        assert!(
            digests.insert(*profile.manifest_digest()),
            "repeated manifest at {records} records"
        );
        let entry = super::installed_entry(records).unwrap();
        assert_eq!(entry.records, records);
        let catalog_len = u64::try_from(entry.catalog.len()).expect("32 MiB catalog fits u64");
        let prefix_len = u64::try_from(entry.prefixes.len()).expect("32 MiB prefixes fit u64");
        for (tag, domain) in [
            (44, b"dovetail/mldsa44/profile/v1"),
            (65, b"dovetail/mldsa65/profile/v1"),
            (87, b"dovetail/mldsa87/profile/v1"),
        ] {
            let mut hasher = Sha256::new();
            hasher.update(domain);
            hasher.update((records as u64).to_le_bytes());
            hasher.update(catalog_len.to_le_bytes());
            hasher.update(entry.catalog);
            hasher.update(prefix_len.to_le_bytes());
            hasher.update(entry.prefixes);
            let digest: [u8; 32] = hasher.finalize().into();
            assert_eq!(
                *profile.manifest_digest() == digest,
                tag == MANIFEST_SET_TAG
            );
        }
    }
}

#[test]
fn version_one_registry_matches_fresh_akita_encoding() {
    use super::{
        catalog_support::encode_prefix_registry, parse_prefix_registry, protocol_seed,
        SetupPrefixVerifierRegistry,
    };
    use akita_serialization::AkitaSerialize;

    // The installed schedules need no extra prefix slots. Rebuild the registry
    // from the seed so the installed bytes never serve as the writer's input.
    let registry = SetupPrefixVerifierRegistry::new(protocol_seed());
    let mut payload = Vec::new();
    registry.serialize_compressed(&mut payload).unwrap();
    for entry in super::INSTALLED_ARTIFACTS {
        let records = entry.records;
        let mut expected = b"DOVETAIL\x01\x00".to_vec();
        expected.push(MANIFEST_SET_TAG);
        expected.extend_from_slice(&(records as u64).to_le_bytes());
        expected.extend_from_slice(super::BACKEND_REVISION.as_bytes());
        expected.extend_from_slice(super::BACKEND_REVISION.as_bytes());
        expected.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        assert_eq!(expected.len(), super::PREFIX_PAYLOAD_OFFSET);
        expected.extend_from_slice(&payload);
        assert_eq!(entry.prefixes, expected);
        assert_eq!(
            encode_prefix_registry(records, &registry).unwrap(),
            expected
        );
        assert_eq!(parse_prefix_registry(records, &expected).unwrap(), payload);
    }
}

#[test]
fn registry_rejects_header_changes_truncation_and_trailing_bytes() {
    let entry = &super::INSTALLED_ARTIFACTS[0];
    let rejected = |bytes: &[u8]| super::parse_prefix_registry(entry.records, bytes).is_err();
    let mut bytes = entry.prefixes.to_vec();
    for offset in 0..super::PREFIX_PAYLOAD_OFFSET {
        bytes[offset] ^= 1;
        assert!(rejected(&bytes), "accepted changed byte {offset}");
        bytes[offset] ^= 1;
    }
    for end in 0..bytes.len() {
        assert!(rejected(&bytes[..end]), "accepted {end} bytes");
    }
    bytes.push(0);
    assert!(rejected(&bytes));
}
