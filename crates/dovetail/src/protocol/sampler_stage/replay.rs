use super::*;
use crate::params;
use crate::sampler_memory::field_ops::ext_i64;
use akita_transcript::{clear_thread_events, thread_events, TranscriptEvent};
use dovetail_mldsa::ParameterSet::{self, MlDsa44, MlDsa65, MlDsa87};
#[cfg(feature = "prover")]
use dovetail_proof::transcript::{new_prover_channel, ProverChannel};
use dovetail_proof::{
    field::Fp,
    sumcheck::{replay_product, BorrowedExt2VerifierChannel16, SumcheckShape, WorkedRounds},
    transcript::{absorb_event, FieldChannel, VerifierSession},
};
use dovetail_proof::{
    transcript::{new_verifier_channel, VerifierChannel},
    work::bind_schedule,
};
use dovetail_types::labels::{sampler_read_label, sampler_slot_label};
use dovetail_verifier::arithmetic::receive_ext2;
use jolt_field::One;
use sha2::{Digest, Sha256};

const DOMAIN: &[u8] = b"dovetail/test/sampler/v1";

// These literal public inputs were used to produce the frozen sampler
// proofs. Aggregate statement binding can change independently of them.
const fn fixture_statement(set: ParameterSet) -> &'static [u8] {
    match set {
        MlDsa44 => b"dovetail/mldsa44/statement/v1",
        MlDsa65 => b"dovetail/mldsa65/statement/v1",
        MlDsa87 => b"dovetail/mldsa87/statement/v1",
    }
}

#[cfg(feature = "prover")]
pub(super) fn prover_channel<P: ParamSet>() -> ProverChannel {
    let statement = fixture_statement(P::SET);
    let mut channel = new_prover_channel(DOMAIN, statement).expect("prover channel");
    bind_schedule(&mut *channel).expect("sampler work schedule");
    channel
}

fn channel_for<'a>(statement: &[u8], bytes: &'a [u8]) -> VerifierChannel<'a> {
    let mut channel = new_verifier_channel(DOMAIN, statement, bytes).expect("verifier");
    bind_schedule(&mut *channel).expect("sampler work schedule");
    channel
}

pub(super) fn verifier_channel<P: ParamSet>(bytes: &[u8]) -> VerifierChannel<'_> {
    channel_for(fixture_statement(P::SET), bytes)
}

pub(super) fn basis(point: &[Ext2], vertex: usize) -> Ext2 {
    point.iter().enumerate().fold(Ext2::one(), |w, (bit, &x)| {
        let factor = if vertex & (1 << bit) == 0 {
            Ext2::one() - x
        } else {
            x
        };
        w * factor
    })
}

pub(super) fn finish_replay<P: ParamSet>(
    bytes: &[u8],
    records: usize,
    rho: &[Ext2],
    claim: Ext2,
) -> (SamplerStageOutput, Ext2) {
    let mut channel = verifier_channel::<P>(bytes);
    let pending =
        verify_sampler_for::<P>(&mut channel, records, rho, claim).expect("Stage 2 terminal");
    let record_weight: Ext2 = (0..records)
        .map(|t| basis(rho, t) * basis(&pending.output.r_t, t))
        .sum();
    let public_weight = basis(&pending.output.r_a, 193) * record_weight;
    let got = pending.finish(public_weight).expect("Stage 1c terminal");
    channel.check_eof().expect("whole sampler transcript");
    assert_eq!(got.r_a.len(), ADDRESS_VARIABLES);
    assert_eq!(got.r_s_tau.len(), P::SAMPLER_SLOT_BITS);
    assert_eq!(got.r_e.len(), COUNTER_BITS);
    assert_eq!(got.r_t.len(), rho.len());
    assert_eq!(got.r_s_t.len(), rho.len());
    (got, public_weight)
}

pub(super) fn last_context() -> Option<(ProtocolSiteId, u32)> {
    let events = thread_events();
    let TranscriptEvent::Context(last) = events.last()?;
    Some((ProtocolSiteId::from_bytes(last.site_id), last.kind))
}

pub(super) fn refused_context<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    rho: &[Ext2],
    claim: Ext2,
    case: impl std::fmt::Debug,
) -> Option<(ProtocolSiteId, u32)> {
    clear_thread_events();
    let result = verify_sampler_for::<P>(channel, records, rho, claim);
    let last = last_context();
    assert!(
        matches!(result, Err(AkitaError::InvalidProof)),
        "verify_sampler must refuse {case:?} before finish (last context {last:?})"
    );
    last
}

pub(super) struct Sample {
    pub(super) records: usize,
    pub(super) claim: i64,
    pub(super) proof: &'static str,
    pub(super) output: &'static str,
}

impl Sample {
    pub(super) fn rho(&self) -> Vec<Ext2> {
        if self.records == 1 {
            Vec::new()
        } else {
            vec![ext_i64(3)]
        }
    }

    pub(super) fn bytes(&self) -> Vec<u8> {
        let (pairs, tail) = self.proof.as_bytes().as_chunks::<2>();
        assert!(tail.is_empty(), "whole proof bytes");
        pairs
            .iter()
            .map(|pair| {
                let digits = std::str::from_utf8(pair).expect("ASCII proof hex");
                u8::from_str_radix(digits, 16).expect("two hexadecimal digits")
            })
            .collect()
    }
}

pub(super) struct SetFixtures {
    pub(super) set: ParameterSet,
    statement: &'static [u8],
    first_event: &'static [u8],
    pub(super) samples: [Sample; 2],
}

const FIXTURES: [SetFixtures; 2] = [
    SetFixtures {
        set: MlDsa65,
        statement: fixture_statement(MlDsa65),
        first_event: sampler_read_label(MlDsa65),
        samples: [
            Sample {
                records: 1,
                claim: -1,
                proof: "000105000003040100f98cb4faf20454c43be93a2185b708b80d509727077be70ca6ac530d614a347e21a35650c1dd596aaf61697e3cba5120cab314fa11fed3539c6860f3314af4a0ba04645ddf00154f933850e18697991db3c13481e28d9091addd7c07b1b7d8d1fa85b07e368c88ff57639dc42e3ed923356903432bd0a63656ed6f32f2d47fc9e1f2c645c841edd4b388f84d55515dad6c1c5484dcf20dd1f384b29683a5ec4d11117a08b752c9e6ca3c6c87afd5c85c78aa9ebaa7d78bec665a6b2c8cb1361ec1094927597918c8e62023e312bb0d0a6ba3a5d8042d07130c9a81938821595fa2cf8beb58437ca12b0833f83af34d9e697f8c8f51ce6a1288b854c7d134944418eca86db500021fbf3fe7489a2b9ac413d6f63a2c76b81a9b7c39cf5a8bb344f3cf0c110e0e224a73175e5c63c2eaf18098d144404f010a12a5f9b2b5c1ce6b1e4521679248300d942daa3bbff691c8daf465951de5a05331d639e6bf67a5e0e107c6e39705ba006643d847e339d913de8e29d086157a59e68ab54fcd8041c9948af063507753270b8f60ee0a29f307e3b71bf115dfa8db040303f91e72d751fda58eb9c31a63cb7ef10e9ab3614cafdc3fbb544aa78d4a490c1511a3dbe839bff709bf4c52dbeb7201000000000000000000000000000000009537fc1db309622f6757d44039e834240000000000000000000000000000000005f774d1fcc4869d5a985abf659fa2b30df774d1fcc4869d5a985abf659fa2b30d000000000000000000000000000000000079556a6d6742861e7323c4f6fce1c63079556a6d6742861e7323c4f6fce1c6300000000000000000000000000000000002eee1b4ae027bd673cfaa686cb6058c7beee1b4ae027bd673cfaa686cb6058c7b0000000000000000000000000000000003962985b73373af2629fb8df3780fcdab76d4d28ef0400be275612658e74a82860000000000000000000000000000000001e43d4333665b3e6753b6b655dd3960eb6e4b2fe053b5672a073934c0758ca26500000000000000000000000000000000010000000000000000000000000000000078895b523f87e1788985d937644c7a85000000000000000000000000000000000000000000000000000000000000000000a9f872098744825224d9343ef61be178000000000000000000000000000000000b98fdf45c17ad7904b7ac8e547c07bb7c92c961bfbd73636e20aea8ad694fe2bb3df328e5173d3d0e60cca65fe73d06a20000000102015830424d79c17a54f1337bd5f17779410200010001000000030b0b1e071b1205038dc1a02c002167876669d47ff0590c4d6438d405d9e8244e0f0eceb9562f7798593fa48c3cd88f0eedc884f24e062741dd84035e9931c931f8e72fd262020c381686d19ea2ff1fe5b557db708efcee509295b40f296e3f441aba21139d64832f0000000000000000000000000000000001c4a2115fd39f952f910b432d694615946d93dd3c1a427b89555e030525b510fcd5c45d0775157d0a9a78d99ad2022787380d976fd4298622c5cc4d9dccef4a91a87d3a3d137b8cf7c830adac7a5fe415466018e34369d2592c026981592b88c8000000000000000000000000000000000039666ef3d32be08362a4a59059f880479a9739f1c4f80dc257a796ae4dda703663bf9261353cc3e9d3d8085b672284ddb4f7bc044660019263b9c5b91c855efef4052a68593e4a59d92cc6c14a7ac64917cb74ec0c4b6b21c129dc407253d01300000000000000000000000000000000002c3db6bfc5db0db2fa0855b00a883289cf0eb9cb66fe48961966c6cc13e9231e1e4831ea95dfe6c90f27ac7a7a0d56c697aa7ae683d60e69cbdd0d0e31753a2d92460dcdcbb7721ef91e70f9670fbee801d2f6bcfa08212d98ff800f3c7117df6db906e6bcd14bea40d06bac7737365a0c5faee7106ae24021d88f2b5bc9090aa9d250229758068d7a6077578ae97404b7e3bb8b3028ed456a65e5090390c48924887af0e802963efddec77174fbd0f70b3c29aec884dd0ada1059b3183b1519d7cd25fd0b0ea1eea64c960bd4042d8aa728b59be8fe02e39cd579485e90bfac130e44db5d0e71adc22776e11f4334937818dd64d2f358ccfb67e608dc357792e7cb6258294768c4771c6131f1592e80fb0cfcf19771eb878a603f8214f74000d3eb5e373934e75ef8dbc2dde8e12cd3ca5ec2b8326c3f1ca3da82be5817e565a70f9d253449edf3d369dace5422c7a9f28f064d37fe3bb5ef29ffe4da03dac075c0b4c908d175c28467e1f040e205d767387046866c0e75b04f31ec318b70293a85392ea9838085361b7f4abae7cb8714f9ab03a71ffc2db3586c9b07eb10346b8a62664c3b5bbae6d2460c788ac16c1cb0c7438df437a80c9a85fd8424e6dd12019e01582f5376a28ffdf94ca951e470d8f710178690d1118b838f98cfc3653397c1d8092ff787c8af57c7bdfe599d8de03f62b92cdf69dcf0b0ec168677d20ecff6e4bedbf4405cf2ee3b8e38b05c07f3acd954d28391d855b45368f770b7aeec4a1b0de47d8c60a8f7e2acc650a6ac9dfd7d028c700150e6340b048c57c5f80d908bd371cae4a61d55fe273d3abda9fb2424a9607b510167dfaaf041ad073f4ffe72dfb6e09ef32d42ca3577f91ecd492907f2edbc18681839439a4d83ca52f3cf85c3d0638354a68cd156a46687950a5e51bf2210071ecca64a2f40f6133d15e2c9be0706b8822c4d3ca094b98dd2e3155a4dc1f8db7cb6d0a28de545ec3775917d247232498bb65d3a3eb432a33f4b77c55f9c9c2d46659127f45f921af9a542ef1d47e47ffaeb6f9f6368a38f55a4717eff3caddf8854342c516f8ce19e9b52d680847f28db0480dc8e50fa63ea4dd215bf9d67eff4a45b6667f32276598713cc0d485945c69320509bd2f06789169ca9a27cebe214715f8cf37d0afc6037366c1c2106b8822c4d3ca094b98dd2e3155a4dc11a0c5aa146aee2ca625eadd2a67ed01a6e430dd36e695a2280d40de8fabcbb37d9a416d258f9900e62e2f54f5a2938e0e31ea5f294667f1faf123baf1311975538f4b80fd08e1682c24e80654b61eed32c9b979dacc89312c389331b4cc669e27272bc982cec04c2c92549cd79b0aa447272bc982cec04c2c92549cd79b0aa447272bc982cec04c2c92549cd79b0aa447272bc982cec04c2c92549cd79b0aa447272bc982cec04c2c92549cd79b0aa442c9b979dacc89312c389331b4cc669e22c9b979dacc89312c389331b4cc669e27272bc982cec04c2c92549cd79b0aa447272bc982cec04c2c92549cd79b0aa447272bc982cec04c2c92549cd79b0aa442c9b979dacc89312c389331b4cc669e28fe524a8621b33ddf6dd5c90409c3d13faf0aad948ff2efe68ec75258c6c9cda49f31fcc03268c8aad8507b022a00ed9",
                output: "c77b67864e14d1f865a04cb68d4dc544b67c5d3c6f462fd7d55fb9cf2ef75711",
            },
            Sample {
                records: 2,
                claim: -3,
                proof: "000105000003040100094d12beb55f46f7d8fb5d9ccc6bb5f72704fbc34ab2d83c7654e2f21ec5eaa3a5c5cf902ab484aa4c8cacffa36b1d9d4c49ac722e51f7fd7d15213828c9d953c44a02146acbcfee01f8bd1cc6eeeb7d53fa56b39e727b4c55b99093e8f6e75f29ca598a49ef757df9f23e8b30a6ef6c162eef0b56b64f3eb0d3eb77abcc409b408e988bb8618c191825eb7ed7c312d82f118627fc2a39cbb631ffec8608a34569bd14fc02d1535350bd82921e40221c03ffd43afbf820532137317ca762cfcf4f25510db59309d5971aca8209f26e393b76fbf290003800a3a5bd2b977c1b572eea63ca34e79ddaaf8c6d30d2e68a13789182bd2cfabf547418965d1f8e89447a5736cee49f030b96d2cae0c9869accb3826cc0cfa2f6d5a4873f7ebc50e7eb45572162b63b6be0c7252988144097dc78c2b9e770e4c700ca0ac6bae780650090bfaa5d62146bc1bb7582ee476a0fc6263d4e4f25fb2a0191381760d8b3f0857127ee5a32feb2b604196c4ec66e2de709ae374961bb1c1c187429c0341c161ca925522bf377762ffdd7126a310c9feb1ff459fd2593886bd0011a8efcc110ce8dc8f8e44da4aa3e72840dcbba25d36f747453d7a2d6c0c9a0bc9e1298f2e2603ec550fe998305fd952d0500000000000000000000000000000000bbeebdffdc486276fc6f482416a05225000000000000000000000000000000000332b09f68624f44251e2059a74232d72932b09f68624f44251e2059a74232d7290000000000000000000000000000000001443ef58859d9c3197b869f19d70a67287c70b1d975f33c0b3e1e70a2424ee91c0000000000000000000000000000000003173ae641459a4f8bdc1ae26a39d6c0d36ac30726d024c63d34720f01cfe3ef6e00000000000000000000000000000000009e0236d0f44cf063eb3329c89428e1d48bda1e3146e15b9c25f34e47a85251950000000000000000000000000000000000309072293a965e608b1ef23917cb3254b4a959263279218911a3d6bdc5f7a8950000000000000000000000000000000004ba965015c2beb7166b8e5cf807d6cd5d3e78c48c7ad5c88f345c11b58af6f5ef000000000000000000000000000000000e72fc4be1bccf0a7fe9b52c114c39937b5b450aadccc79d5633d7be1fdee4a75b00000000000000000000000000000000016b4ba7e751a37b8184628fb102816f0bc55596b1c01700813b1d3b203eda7fcc5fc3c617c131e7c46f5994cee9bc4b83024260d0301792c99626331deb3c9afde7a98ed1602bef78dbbfd01b7f67ee9303ab04b8cbae8c26bdf9dc155b9f0f26630200030200002df5c2b6217f399ad3bd594eac717e8f0100060102000500010019171f2914070316066c9559ce2a95872df0c365e75bec64a689044a052bc66d520b1863aa7bf59e7e4a8e6fdf88ec890f2c20bcdb69f4e785b68e93aa8d57ac48b825fd3f551723cef72ea807b20ef03fcf983f16ce4d39aa421d01678e7e6b7c1b32ddf38f3c0c14d14b75ee96553da8ab29dc7da5227900a99b2efe48e108e93c71fc94463e84a0ae44a7e0f2b47ed0d9e08072a1ae1202d3928afcd5282bf02c09de945c218474adf02e3c5fca5aaad3502fa2210d5a1074c0b91ed68822fb64c0dee58db6eb8b8f0f866bf0dbef5c4dab1654cd0c84f64c829b4d66a3a0d99ec63a06ce8b9a53056ba5eb5e8614fb49556bf8de5b22dcc013ad7a7b005522372d475b3824ee7ba72441f49a520d065a62d26e1ee61323d3b3260aa72490b4ece7b86ab579d9bb0018cd883a1b2a0aa9d462b97988b91c4eb8ef894d65b4e3c4c129e301fadfc545a429dad3ff856fc771190214f41a2b5d08f200e932b0bd28410e01a904c9464bffc2784fa7f622a360cd285c5214c723361adfa9a429705bb0fd49e12674fbe5161658bce76dd8ef7932a1ddab1c34c10df0616c14420c97912cd5d5a2a51af96c5e2845fd0381c0ae872a9bf84cb64630ff0eb8f14c8cafa59b45cbc05246ec09049dcfbf00d01b48217cc2f6277ef3ae53d561ce39495c72fdf2afd8e8b55f86069d2a443651905ef17e116c61dabcc478bc2892375d8d9555d9f08501e89e1e1422e45fbecd466786ff2740d305b18c71a59ac5b5e45ef7845d40e17b65f5192fc8f81e3f7552e6705de0568039e3939b027ba140ca79db9079b308883d50a7724d15c6246e7419a12198a94ddb9c0f25f553df377cb44d1bb175026e3f5816c5b93b8f71e9047c00183306b46935df49eede253d31358865466665d4ab98167c2170acac41d173cd2703ae7eea8eceeb715c45628efe1c4db63e38e0433fb2023a05348f252803363dc062e2c9e31170f5de87659167bb063f652102d65dce4b792dcfaa0f2929021805e768514e11209985e5bcecca1667bd2cd0e69bbbb48ad1f775b92c3ea7e6d19bf6d0f9bf45aebac8895201c0c7a013f0e158358f9ab0eda81d4a563efe2abc379d65a6f67b4c6d190027f0e09e5d1200e2d2c77e613dcc81cd79090e42a621acad8373517737dc0aaa58929e1be39053b44fecaba783a8b75f0418f9619735ebec387e8c75582c7702c03b8f08eedee1dac9ad04d7a02f2ad3799e628abaa0ba898745e4a4985c46e0136f3d2884e2c0820d599e0e6d34175307bf1088be4c27adb1bac986676562c907a653452f5cd1c7289eb39c6a394a2f8e78f22ac1fdba80f27126bd63d25442ac2f452b3d2dd468acf294a9fd1c730d15dbeb15ee6bd83c06aa7b301e746b658126c27f99f13f48e88ccd84827134dcbeabe9b6370b8a9495a29f54ec6308b9db09bee3760d30b47501c2d44c4f3d43dd83ce8c2f58002ec6df3f4fa32a405d18b4546a9befab4021cd9a13c1f4f242bdd66bb9eb75172fe8282ed4f41e7a25e072455bb7231163de15fa21e31d33bc7d8ebff2e95cf4ffd0c8bc70700421e690ace1d7ce899e637c070fa37a48994d0ee31a71f7d935f177990f3431931ace1bf45ac0add8c4cf7cb2d350a876fa4245cea3effc11ddb0ffdfa09e52fcc9b7c374fdc6c52b0fbd39ca104226feda779690ba1c9705d9a9f01dcf12b05f08661efa04bf64df81b7e626c4466efd36ce4a0bb1472663869f0c8b55d4bef86e83ce0754d91d0ad2cef51efb0e6807de8fe3b6af5dd05c02c6ce23cafcf5009e45b1d3f4982795ded1d16c10e5b7403c94517fa759637ab571726796140a2384b282768dfb061892f0428480964c9173f95e25d364f519295fee369efd1626f417b4e487c40ce78125ac130f938ef65fa3ee19fe2eddc30a5f82aec2bf6994d48a96c66978fe9796335edfd2c72ca0ccf1326aef69d010e54569b45e0642f7590ced39e8cdde79d8085503c807e9ee22a808da6b77830e3028873b3a5f2a021b6ad0f314914e42b6c58e617b8ac411e34ae64b3d22aaad5ea65c29093283feea881e3294cdde79d8085503c807e9ee22a808da6bbf2b7c8d26377cece900e4614a25203fa5604807892f56abbe66d499690fc81622aaad5ea65c29093283feea881e3294914e42b6c58e617b8ac411e34ae64b3d22aaad5ea65c29093283feea881e3294bf2b7c8d26377cece900e4614a25203fc7638fb09ec8b50959725ad4cd057e407fec5322095b3efb000178baef221390816cc82b6d40224f29c6e02acd232587",
                output: "665d62e05b058eb3ffc5a76e330574db618df0a5519c73bd4cb036ad4b878e70",
            },
        ],
    },
    SetFixtures {
        set: MlDsa87,
        statement: fixture_statement(MlDsa87),
        first_event: sampler_read_label(MlDsa87),
        samples: [
            Sample {
                records: 1,
                claim: 1,
                proof: "01000000010000020658a51682f3d94471d98aeefc41f43a1d093af3774371c68b213666e6c9a3cf9c3b7ac3f573c8731f74c907742d5889cd51d3bb3345b62b30a5bd05de347594e0ca0a592677137d1c9cdb2b9d64c537eeb2be8bcacbef7d229546a2d0a507b29a21289c42508fbae9d148b3dce71cdee556aa029b69e5d2d79504dc159bb8de88f8f2c0dc7e3cf8abf936718a87666767262c749ce9cf63bd7d3f4b25a58e2b457840d6036ead67fe524b5bcd19c4c9a8907e8fe050bf89f3a16699923395bb4a834c65cfd09ca42d1796a5c3b0063c53f7374159001ea3f935704ef06be98b910e077107abc45c99f109baa8f75c23dc4bb61f44939946c3ccc75b7273d117fda110768552041d81407cd06d8ddac75e9e03ebd9bb969955c66ea00f852e5ac72e030dfd1921967f60d625e5dd708ef446fad9c3881605870c786ac3daf95e1da82a1f8cfc18ec8a1b51fe8843a03b32898aa38437dec6eeb1d21a9ec054f2cf3762ed80a01b0a0676cff8bbab341e7518b46b484907f6b6025473e598f6adcd30fb019398f8e85fc3697956beeb9c5e43a7ec82a9a610c40115161bbd86724a522d9535aa679b756c6827118c8ae40905ed31593a91862d5c45cbc58ee812a94401626be1132798f90a00000000000000000000000000000000d073d4f545fad1530c6d751daffcf9b900000000000000000000000000000000003deea0ac2e6c64b4461043ce129d9fdf3deea0ac2e6c64b4461043ce129d9fdf00000000000000000000000000000000034b95c9f01f9771aa40ad2fb45bc5e901f2e9e1b06d821b7d257df296273fa737000000000000000000000000000000000d34708ef1c3439f56f28a59b25ce6d1a4761050694ab38a739fc1763e4a8de9970000000000000000000000000000000000fd4c89b9a536a5bcb944923f48d1ce71513866121ce8eaa47dd56a6383e3a1600000000000000000000000000000000000a90f66fe90294079986c1c9c50e53035ed19ef1cfaccc0c673c82589eae0f2b4000000000000000000000000000000000300000000000000000000000000000000d3056077151d3eecf029f5197b01d0d70000000000000000000000000000000000000000000000000000000000000000007606b906bfa60b42455c0785c088ec3800000000000000000000000000000000024ea1401064e8c1794241e21ce9dbeff2425c6eda8e50711b4b7e5ea299cbef4b04865f9f309ef3a0c0838d422d5d5665010000000000f0ee9dbbc4a9b594535e16d6c075a7ce000400000000010102002411120000040e4f439af3b05bd699556db28578da347ed8d3af258f342dae9fb246714992845b9cc8888248c8931479af3c81e078b7bfe363b51104084a883a11a79da7825c05b498347cafe39e25cad40069c45780da1b4a4905308838cf40101051c1fdedfc00000000000000000000000000000000131cec5934f9292f3c929f7a42942c8a9b1cd55d9f32860019591d79dbc1a5a5f4cfe47cc4e7fe2f3629de1c3ad47f2fbcaa071db0bb875f52af65a7abded1712fb0121773391d3b26e4f6a67550f495fb5b695683d6ec4014bc0583052e50840b000000000000000000000000000000000bc420703d94ea14c089d748b7559f776d73bf6830b52eca6d3675706fbf37d004bce0e7c0010f7b12bb56b7ee86416723ccaac80fbd9bef20c26aafab6ec7965deae5c1162ef53496bacadcb06e6764364af234683aec11674792e364cafc4a770000000000000000000000000000000003a4e78d74b06d001462ce5f24dc226b1b7936c5c744f838d70c10a22cf4dbcbefa5c8093b1f4bc3fdff976249ee6afacfd1c91d4c29bcb473c0e8727f9dc75eff3f7f87dd11c58b88f7fde9460aab7d30ece11dd8eb1203b9e498eb4d8b722d05d0eebca51a0d48aebf7a04734e59a3cd14d095ab04dbddf44d0c92f92203bd69b6ccaab18a503e873487c1e1134a111d9fcb9d756a3cb1e32a221ba1c422d126884f4ba3589c377b80e64d6bb03d02d8eb37c42e4ea136ac79296b8362bcf23e170460f5dd3828852bc19abdb8ac7407583000f3890c112602a2d2fac4349417850b6ed92b0788bb9bbe4491adb4b188367e713f080fcb01f3276dd72c1a121b64f2d436ab106e2a8324b7022b3a72d6d4da386c8806c7b27312a330058a43b4a664ebaea17d60ef1aa203f23b9b9f2e09ed5945e513cc5f1091cc8da74f83be96280b13bf58e2d7624f19ac80d04e677544146c20fd6c02ae0f26f282e5f688dbd83b3f7dc9b354ce436cbe66aaa07929ef56784adbb53eb573c88b25a2bed8818dd2c2213ffb4fc09c3d9fc40cace26f73b76a1abd1158ff3abaf7fbce70adf23f7bc693381a51cd05658f0d12b9b49d521f846c26401702785df51555303148cb3411b13e1a46eb3050cc31cd08b5e78b029aadf819a97f3e576ace2292abc51a3cfa015b7993f794e876672037297954cd972e0cf9a705fc86588c8cf11f877df2123506286af4d5113a834cfdd972c3fc6924651c5632be3569089550c863387f9403d775b56bd7f049b72622ac6bc1e32f02cc490f2e1714d0c9f35c2cbc5786f396546e463326c2023e1a21436f301d79c46504c263099afa265476816e22c7e732ecf22164de77f54ea7f2bc930ab3e44a5ef007bf147bc2cf8891277fe94f9b93f14b2e9d3d3d8c36750721b024d369d5eb2859c534cf1e7634376b8ab9babea704735e72b04f81306217637f455135be148e01b6915c7f30abe5d3f23060a1f2f67594d80e6a02c70dbf889fec06b6a856eefafd747cb3ff3efaaaf869c12eee4d81dd1b1b48142cf71f40e09a085781a7d7bbe4799a1e578905b5c11b2aeadeb2337cf03977790530a580e6ec6d5c02770fdb21e86c4ed2a266ed84d1a369d8cce0b7eae58868eb3d15349883ad8894dd18c40554ee101af2554c4e69c0d36d99735e72b04f81306217637f455135be14a567b61e12f93c1374309334940194e2a606b802e9118a2e12bcfa7116ef08e9b7b08c274172545fdbaa7140e90e1025426c695df6f5cae9309749b8e7d6b8252c199153cacc3b7201f1ebbc81431fd053165d96d8e91ba02c9717c9febd52f2209a6c5c61701670871631dc9061507b209a6c5c61701670871631dc9061507b209a6c5c61701670871631dc9061507b209a6c5c61701670871631dc9061507b209a6c5c61701670871631dc9061507b53165d96d8e91ba02c9717c9febd52f253165d96d8e91ba02c9717c9febd52f2209a6c5c61701670871631dc9061507b209a6c5c61701670871631dc9061507b209a6c5c61701670871631dc9061507b53165d96d8e91ba02c9717c9febd52f22a926e4c2f2550f6a637fc0bc376a01a9f1a72691dce679084408c9b19269c6fe83e658afd8f319da2dbd50b6a4a42a6",
                output: "33cb76dbf58c0f8e7e15e831f9cb4d054d04f367dfd3e5c9af9ccc7ebd84f00c",
            },
            Sample {
                records: 2,
                claim: 3,
                proof: "010000000100000206001978f34f7a8fd69e86a2ce52b9f694fc04a38b15da6c24b3abc090dc0ee3dfe2fd2daf59213a36bfe7a24ae4990ed07821de380c43dc259a2c0739a76bee5a282e07de5cecee1d23cb86ab5c983dbb56782ce7f73dcc8f95b77fa0501820128206fd3ac76af16fc27dd89075072562e3ae0101bf1a3122ef444e3f7c93d5069f69a726db2dc52032a0ab76fd8ec687341887f2dbe1e1f04fe9f1e0be7c7dad8b5057b20257e4e171394cd48cbc9bc6611006ec776623f2445f185a6922be61b9755a6811fdb9a40c669d80cfe0dcbefb792e4829038f61e81b8329418350d102e9cec25d40d0b7649d70294135662a5622df802ee29cf71556138b0e1b1d121e3cd1cfccbf0911f59556b84e494e2e34235e125a75af5f4021057dc4c2bc544bb9faf4ee76b4f4c3b4d9ad63db25bb3508c3be7819e000677cb04af06e67f0651c9f0c65daf64e66d19e66a1dcb01bc0217d8da0922d67abd1678b46b8984a9e63b8c633772afb0087713de9b7608afcb7f04dd0e5f7ddc148c456ffbf42ed67fe375675f599d95481dcba532a30107318de9f503a6b76b302adf236a8fd71231385d2338febfc86944d80a9663a210a801fdf6c1a4d9e8ba6befb14c231bc095df7d92688619d14850100000000000000000000000000000000d049140e0c758b3ce6f36642cdd8cb500000000000000000000000000000000004b60480c1c8e0c9f66f9769d51b445b2fb60480c1c8e0c9f66f9769d51b445b2f0000000000000000000000000000000002909b743b5d86002a24ab5acdbcb43802775c3fc531b883611cad67ba4e109d9e0000000000000000000000000000000000ec4cb1ff383369f8458d5b80ecc8c9811598f40bcf20491698cdb7ea099d0831000000000000000000000000000000000be0438550368d42b49a409699ad725062349208f0d93ceafa043a1d4055eacd4f000000000000000000000000000000000113233dfcd02591a0fc3c51b7ac00685aecb2ab682e661b35d76c8c299db61db8000000000000000000000000000000001144b3e94afd1bc98a3b35f8eec6be28d84bc9315da5b0259aefd4370873ea6f1d0000000000000000000000000000000002dc98721f4e1c85447d3c24ac76d7a0dd2689436e331ad8636a7cf25004690bdf0000000000000000000000000000000003e1b784fa088a82ed6d5bf4d7ef25d0d8c05c3e56777f90a51816c2f5a8855bd0df0824e9979afeb338c5d2fa48a96f8900d8bbda5cb6bc3c504549f4a498e000de9b6cc73e5f041ac384d217c91b1f230a57a7e431dd1036bc6cd27297e399089a01000200010263b5608cc56d6bb254290c8fe58a12ed03020102000200000102070b0a01061c0012a044c3ba78ac688e1fe278d569b69246a10fe1a0827e8a2abc2c64e5285f6e54a6ef841e590120111fa875e6edf7eac8f249633fd6aa660b7830dbf6823936ca5a0db05361f2c4608abe31aa8b1e5e64169f959c0200ed359a3e23b8ee702ef90000000000000000000000000000000007322dc87b06d5c1ada3c43cac28ee9cc27d9bc9292e5f9b63f7a4d7cc7fbd7ac786c68cac03bffb0b5e10a9d40f3fb84d19e6dbfe82e773477a6b466f57f619a0429649b6a15cff50f529dde787e25c062942719ef25cb14442228cc2ae30071b0000000000000000000000000000000002e9ab43577dbaabb4bd7cc3743d3d65a38e19a58caf166a132bd812f1c4313bbe3b4282d58b8d3029363d40dda6e8b9b5dca8fb009f870e9a6e3298c58ef77fff4e133a3a386a49781279e51a2cce01bf789af8c76e468ab06ff7f4e216490290b8ee7538de39202b945f531d17b13bc30e0236387fa797953b21a9e9e108fe1da635e3e2ea56fa8db90b39fbce43b593d55f905ca9a47316d3167cf5c898b4b2238131b4b4cc76a9267889ccbc2e05842eea8270e0c90dcc029260322959379c17e1c80c48aca2fc61aed6e4efe423bd5714c6891231965d6bd3b7d51b8fe7a996084821eeebec8d058795a4c3f92a30fcc5ecc5988429fcbb0d076b151ac41c162672868a0c56b45e91ca06d5aed0606f4c1fa35281f9002b82a20ec4c924d88e249dc62d663a4a7d28ea8fe416c3f3c20c6a77539847e64fc1d5e992429246d3c139cc77564b4648b705f87d49bbe7f40901dc0f0913f1e1a9354e79421b012817782b34278c5bded6445751c5d16f9fe637ae08f77ebd690fdbdbd7102d4ee1c1df2d2da742c2d68e51793fc2ae2e43766277dc3058c7bd8097cf7be4449d9a24ef2850c6e44cec7d74f9573d115178e3af814588e96a678a7ee90f906b35f6ee7d02743d00fba6efd3f260aab3b3fdb80921804a104eb4b4fb15af02c641e26811566ba11c059ad102df39c930b6b9a86ab91055d37efd64bb8ad99a0a2f8d9220a3388eebb6332e863b8fde5fd0d3700819649454ad833c500ef44e096da0227abeccd909b9dea7811e8a04f142387fdab70590be44403b4c52fd45d4aecab7c1d8f87f58aaa0755e5ba057466319316cc47d154404de8e2d21a103f905ac93f72f72e98ba2a4b5c0410d66c064cf88d3b7f4c0edf480fc53d44038ce737fde58760166736e103eadfe2249f6aacbcff3ece34f35d0b8daf4b3f3b1397e75cdc520ab008a79a7a12cd8473a7c2e30fd76fe6e7d6c951e26b0a161a55796e3514f5d3419afea019336c4e5081c53c397571168a4c759ffc6f074b2509f66265938b6209abe3aab86096ada51b9e345f67463116a1177d34a1fda0734581b0613d94fab304239f1c8bb690d5c9ba419c33b30275500a7c38fe9e0709fd98ba4f7049e8d1b3c917b7953fd57591baa9a7a844e08acd3eb53eaa0d7a3cc4725d1b0924d8255d782be9b39d8334b82cd789dee7acacdaeb017f4035157678bcd4dfac87d69d59d920edb68aa0f05dab7ed82378a82c5858d8c58568935f9f560f79b807045560703206106caaaca430fefe6d8dfc1043f7ff128292ef68ceeea73bb7ee94c15d67c8ae983192e3f0954696c81796a5a2cf0316be4ddc7cfd87445e85f23b9451ff169e45eee84539658f5204f81fb022d6895be0c2ef2b25a008dac933c8d8da5e89eb82ff212a1c35c2d412228edd7213912064316f452e6a657e2c2ee11d1c436f7e7c5aa279c42e6a604c4a0e3428f2338e1b4e6463b687fc88459abb82006bc0449a575e2c2cce600d179c433ca49dd8555100d2282ab3f93b4f211c452e1663d4709cb9182134fe2963e62ff4f001bdf1eeed3f45bd37c9755175220528b187e730c07248987dace559c47adcbc85e2de4154a406c50d4c51f3dba2330810a80b5a5f07bbf7340472ce9c05fdff1653edef0725b0eca89213413a2cfd10fa29ea95cc2febc7288b09fcc33f89f51da07c8e14d0ccd58e2a956802a9bd51165a7fc75fe681eb0e31aebc6987207d02c3edef0725b0eca89213413a2cfd10fa220ea39a1d810cb41b8c02f2f3711b02d7ccbb415cb00e5e7bf097c3894dbefa2a7fc75fe681eb0e31aebc6987207d02c07c8e14d0ccd58e2a956802a9bd51165a7fc75fe681eb0e31aebc6987207d02c20ea39a1d810cb41b8c02f2f3711b02dc7b7319c42afd56b68c0727dbfadbc834cf3ede58982e67344b895f271c63acad5d0a7b0cf45e29eed82804977a10f5c",
                output: "fde1b68e198a4242f8f4b20ebd61277260138ed35286baed76ba4317aaca401a",
            },
        ],
    },
];

pub(super) fn peers<P: ParamSet>() -> (&'static SetFixtures, &'static SetFixtures) {
    let [a, b] = &FIXTURES;
    if P::SET == a.set {
        (a, b)
    } else {
        assert_eq!(P::SET, b.set, "missing sampler fixture");
        (b, a)
    }
}

pub(super) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    bytes.iter().fold(String::new(), |mut hex, byte| {
        write!(hex, "{byte:02x}").expect("string");
        hex
    })
}

pub(super) fn assert_same_output(got: &SamplerStageOutput, expected: &SamplerStageOutput) {
    assert_eq!(got.r_a, expected.r_a);
    assert_eq!(got.r_t, expected.r_t);
    assert_eq!(got.r_s_tau, expected.r_s_tau);
    assert_eq!(got.r_s_t, expected.r_s_t);
    assert_eq!(got.r_e, expected.r_e);
    assert_eq!(got.f3_leaves, expected.f3_leaves);
    assert_eq!(got.f4_leaves, expected.f4_leaves);
    assert_eq!(got.f5_target, expected.f5_target);
}

pub(super) fn output_digest(output: &SamplerStageOutput) -> [u8; 32] {
    let mut hash = Sha256::new();
    for values in [
        output.r_a.as_slice(),
        &output.r_t,
        &output.r_s_tau,
        &output.r_s_t,
        &output.r_e,
        &output.f3_leaves,
        &output.f4_leaves,
        std::slice::from_ref(&output.f5_target),
    ] {
        for &value in values {
            hash.update(dovetail_proof::field::encode_ext2(value));
        }
    }
    hash.finalize().into()
}

#[test]
fn sampler_first_event_changes_first_worked_challenge() {
    sampler_first_event_changes_first_worked_challenge_for::<params::MlDsa65>();
    sampler_first_event_changes_first_worked_challenge_for::<params::MlDsa87>();
}

fn sampler_first_event_changes_first_worked_challenge_for<P: ParamSet>() {
    let (own, other) = peers::<P>();
    // Hold even the nonce fixed. Only the absorbed event changes between the draws.
    assert_eq!(own.statement, fixture_statement(P::SET));
    assert_first_challenge_differs::<P>(other.first_event);
    // Exhibit a valid nonce for the other event refused at the very first work check.
    let refuses_first = (0..=127).any(|nonce| {
        first::<P>(other.first_event, nonce).is_some()
            && first::<P>(sampler_read_label(P::SET), nonce).is_none()
    });
    assert!(refuses_first, "a separating first-slot nonce");
}

#[test]
fn sampler_replays_frozen_proofs_and_outputs() {
    sampler_replays_frozen_proofs_and_outputs_for::<params::MlDsa65>();
    sampler_replays_frozen_proofs_and_outputs_for::<params::MlDsa87>();
}

fn sampler_replays_frozen_proofs_and_outputs_for<P: ParamSet>() {
    let (own, _) = peers::<P>();
    for sample in &own.samples {
        let bytes = sample.bytes();
        let rho = sample.rho();
        let claim = ext_i64(sample.claim);
        let (output, weight) = finish_replay::<P>(&bytes, sample.records, &rho, claim);
        assert_eq!(hex(&output_digest(&output)), sample.output, "frozen output");
        let mut channel = verifier_channel::<P>(&bytes);
        let pending = verify_sampler_for::<P>(&mut channel, sample.records, &rho, claim)
            .expect("honest replay before wrong weight");
        let mut production = verifier_channel::<P>(&bytes);
        let actual = dovetail_verifier::sampler::verify_sampler_for::<P>(
            &mut production,
            sample.records,
            &rho,
            claim,
        )
        .expect("production sampler replay");
        let a = actual.read_evaluations();
        let b = pending.read_evaluations();
        assert_eq!(
            (a.beta_b, a.ra_eval, a.val_eval, a.c_eval),
            (b.beta_b, b.ra_eval, b.val_eval, b.c_eval)
        );
        let result = actual.finish(weight).expect("production read terminal");
        assert_same_output(&result, &output);
        // Compare the next draw as well as consumption of the frozen stream.
        assert_eq!(
            production.challenge_bytes::<32>().expect("production draw"),
            channel.challenge_bytes::<32>().expect("instrumented draw"),
        );
        production.check_eof().expect("production sampler EOF");
        channel.check_eof().expect("instrumented sampler EOF");
        assert!(matches!(
            pending.finish(weight + Ext2::one()),
            Err(AkitaError::InvalidProof)
        ));
    }
}

fn initial_slot_point<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    label: &[u8],
) -> Result<Vec<Ext2>, AkitaError> {
    absorb_event(channel, label, &[])?;
    clear_thread_events();
    draw_point(channel, 1, 0, P::SAMPLER_SLOT_BITS, WorkClass::SamplerPoint)
}

#[test]
fn sampler_refuses_cross_set_proofs_at_initial_slot_work() {
    sampler_refuses_cross_set_proofs_at_initial_slot_work_for::<params::MlDsa65>();
    sampler_refuses_cross_set_proofs_at_initial_slot_work_for::<params::MlDsa87>();
}

fn sampler_refuses_cross_set_proofs_at_initial_slot_work_for<P: ParamSet>() {
    let (own, other) = peers::<P>();
    for (producer, root) in [(own, other), (other, own), (other, other)] {
        for sample in &producer.samples {
            let case = (producer.set, root.set, sample.records);
            let bytes = sample.bytes();
            let mut honest = channel_for(producer.statement, &bytes);
            assert!(
                initial_slot_point::<P>(&mut honest, producer.first_event).is_ok(),
                "{case:?} producer's statement and literal must pass all nine slot nonces"
            );
            let (site, _) = last_context().expect("honest ninth slot challenge context");
            assert_eq!(site, draw_site(1, 0, 8), "{case:?}");
            let mut prefix = channel_for(root.statement, &bytes);
            let point = initial_slot_point::<P>(&mut prefix, own.first_event);
            assert!(
                matches!(point, Err(AkitaError::InvalidProof)),
                "{case:?} passed every initial slot nonce"
            );
            let expected = last_context();
            let mut channel = channel_for(root.statement, &bytes);
            let last = refused_context::<P>(
                &mut channel,
                sample.records,
                &sample.rho(),
                ext_i64(sample.claim),
                case,
            );
            assert_eq!(last, expected, "initial slot work for {case:?}");
            eprintln!("sampler cross-set {case:?} last verifier context {last:?}");
        }
    }
}

fn first<P: ParamSet>(label: &[u8], nonce: u8) -> Option<Vec<Ext2>> {
    let bytes = [nonce];
    let mut channel = verifier_channel::<P>(&bytes);
    absorb_event(&mut *channel, label, &[]).expect("read event");
    clear_thread_events();
    match draw_point(&mut *channel, 1, 0, 1, WorkClass::SamplerPoint) {
        Ok(point) => {
            channel.check_eof().expect("one work nonce");
            Some(point)
        }
        Err(AkitaError::InvalidProof) => {
            assert_eq!(last_context(), None, "work before the first challenge");
            None
        }
        Err(error) => panic!("unexpected slot work error {error:?}"),
    }
}

fn assert_first_challenge_differs<P: ParamSet>(label: &[u8]) {
    let selected = sampler_read_label(P::SET);
    let (a, b) = (0..=127)
        .find_map(|nonce| Some((first::<P>(selected, nonce)?, first::<P>(label, nonce)?)))
        .expect("a common one-byte nonce for the two one-bit checks");
    assert_ne!(a, b, "first worked challenge after the other set's event");
}

#[test]
fn sampler_crosses_mldsa44_statement_and_first_event() {
    sampler_crosses_mldsa44_statement_and_first_event_for::<params::MlDsa65>();
    sampler_crosses_mldsa44_statement_and_first_event_for::<params::MlDsa87>();
}

fn sampler_crosses_mldsa44_statement_and_first_event_for<P: ParamSet>() {
    let (own, _) = peers::<P>();
    assert_first_challenge_differs::<P>(sampler_read_label(MlDsa44));
    for sample in &own.samples {
        let bytes = sample.bytes();
        let rho = sample.rho();
        let claim = ext_i64(sample.claim);
        finish_replay::<P>(&bytes, sample.records, &rho, claim);
        let mut prefix = channel_for(fixture_statement(MlDsa44), &bytes);
        let point = initial_slot_point::<P>(&mut prefix, own.first_event);
        let expected = last_context();
        let mut driver = channel_for(fixture_statement(MlDsa44), &bytes);
        let last = refused_context::<P>(&mut driver, sample.records, &rho, claim, MlDsa44);
        match point {
            Err(AkitaError::InvalidProof) => assert_eq!(last, expected),
            Ok(_) => {
                let (site, _) = last.expect("all nine initial checks passed");
                assert!(site != draw_site(1, 0, site.round) || site.round == 8);
            }
            Err(error) => panic!("unexpected initial slot error {error:?}"),
        }
    }
}

pub(super) fn read_draws<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    n: usize,
) -> Result<(Vec<Ext2>, Ext2, Ext2), AkitaError> {
    absorb_event(channel, sampler_read_label(P::SET), &[])?;
    let mut slots = Vec::with_capacity(P::SAMPLER_SLOT_BITS);
    for i in 0..P::SAMPLER_SLOT_BITS {
        let round = u32::try_from(i).expect("nine slot coordinates");
        let site = draw_site(1, 0, round);
        bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
        channel.work(WorkClass::SamplerPoint.bits())?;
        slots.push(challenge_extension_prebound(channel, site)?);
    }
    let _ = draw_point(channel, 1, 1, n, WorkClass::SamplerPoint)?;
    let read = receive_ext2(channel)?;
    let mix_site = draw_site(1, 2, 0);
    bind_draw_list(channel, [(mix_site, DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::SamplerGamma.bits())?;
    let mix = challenge_extension_prebound(channel, mix_site)?;
    Ok((slots, mix, read))
}

pub(super) fn read_handoffs<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    n: usize,
    input: Ext2,
) -> Result<(Vec<Ext2>, [Ext2; 3]), AkitaError> {
    let width = P::SAMPLER_SLOT_BITS + ADDRESS_VARIABLES + n;
    let shape = SumcheckShape::new(width, STAGE1_DEGREE)?;
    let mut borrowed = BorrowedExt2VerifierChannel16::new(channel, draw_site(1, 3, 0));
    let mut rounds = WorkedRounds::new(&mut borrowed, WorkClass::SamplerReduceRound);
    let claim = replay_product::<Fp, Ext2, _>(&mut rounds, 0, shape, read_check_id(), input)?;
    let leaves = [
        receive_ext2(channel)?,
        receive_ext2(channel)?,
        receive_ext2(channel)?,
    ];
    Ok((claim.point().to_vec(), leaves))
}

fn before_second<'a, P: ParamSet>(
    sample: &Sample,
    bytes: &'a [u8],
) -> Result<VerifierChannel<'a>, AkitaError> {
    let mut channel = verifier_channel::<P>(bytes);
    clear_thread_events();
    let n = sample.rho().len();
    let (_, mix, read) = read_draws::<P>(&mut channel, n)?;
    let _ = read_handoffs::<P>(&mut channel, n, read + mix * ext_i64(sample.claim))?;
    Ok(channel)
}

pub(super) fn read_wire<'a, P: ParamSet>(sample: &Sample, bytes: &'a [u8]) -> &'a [u8] {
    // On an honest wire, prefix replay succeeds exactly from the last handoff byte on.
    let (mut lo, mut hi) = (0, bytes.len());
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if before_second::<P>(sample, &bytes[..mid]).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let prefix = &bytes[..lo];
    before_second::<P>(sample, prefix)
        .expect("complete Stage 1c")
        .check_eof()
        .expect("exact Stage 1c wire boundary");
    prefix
}

pub(super) fn sign_point<P: ParamSet>(
    sample: &Sample,
    bytes: &[u8],
    set: ParameterSet,
    len: usize,
) -> Result<Vec<Ext2>, AkitaError> {
    let mut channel = before_second::<P>(sample, bytes).expect("matched Stage 1c");
    absorb_event(&mut *channel, sampler_slot_label(set), &[]).expect("second event");
    draw_point(&mut *channel, 2, 1, len, WorkClass::SamplerPoint)
}

#[test]
fn sampler_refuses_second_event_before_first_sign_challenge() {
    sampler_refuses_second_event_before_first_sign_challenge_for::<params::MlDsa65>();
    sampler_refuses_second_event_before_first_sign_challenge_for::<params::MlDsa87>();
}

fn sampler_refuses_second_event_before_first_sign_challenge_for<P: ParamSet>() {
    let (own, other) = peers::<P>();
    for sample in &own.samples {
        let bytes = sample.bytes();
        let rho = sample.rho();
        let claim = ext_i64(sample.claim);
        finish_replay::<P>(&bytes, sample.records, &rho, claim);
        let mut wire = read_wire::<P>(sample, &bytes).to_vec();
        let end = wire.len();
        let expected = last_context().expect("last Stage 1c challenge");
        for foreign in [other.set, MlDsa44] {
            assert_ne!(sampler_slot_label(own.set), sampler_slot_label(foreign));
            // Try every canonical one- and two-byte nonce, stopping at the first witness.
            let separates = (0..=0x3fff_u16).any(|nonce| {
                wire.truncate(end);
                append_nonce(&mut wire, nonce);
                sign_point::<P>(sample, &wire, foreign, 1).is_ok()
                    && matches!(
                        sign_point::<P>(sample, &wire, own.set, 1),
                        Err(AkitaError::InvalidProof)
                    )
            });
            assert!(separates, "a separating first sign nonce for {foreign:?}");
            let mut driver = verifier_channel::<P>(&wire);
            let last = refused_context::<P>(&mut driver, sample.records, &rho, claim, foreign);
            assert_eq!(last, Some(expected), "before the first sign challenge");
        }
    }
}

fn append_nonce(wire: &mut Vec<u8>, mut nonce: u16) {
    if nonce >= 128 {
        let low = u8::try_from(nonce & 127).expect("seven low nonce bits");
        wire.push(low | 128);
        nonce >>= 7;
    }
    wire.push(u8::try_from(nonce).expect("last seven nonce bits"));
}
