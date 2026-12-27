//! End-to-end devnet tests for the BIP-300-style drivechain soft fork: treasury bootstrap,
//! deposits, peg-out proposals, grind-recovered votes, approved payouts, candidate kicks,
//! the consensus restrictions on tagged outputs, and miners that break any of it.

use std::cell::RefCell;

use scruple::chain::{now_unix_secs, ChainError, ChainState, TemplateOptions};
use scruple::crypto::{address_hash_from_pubkey, generate_keypair_from_seed, sign_message, Hash32};
use scruple::drivechain::{
    initial_state, Bundle, Candidate, DrivechainState, LocalVote, Owed, TaggedKey, TaggedOutput,
    DEST_LEN, MAX_CANDIDATES, PROPOSAL_BOND, SLOTS,
};
use scruple::drivechain_history::{BlockHistory, Cast, EventKind, Refunded, SlotTotals};
use scruple::params::{
    Network, NetworkParams, ADDR_VERSION_MULTISIG_SQISIGN_L1, ADDR_VERSION_SQISIGN_L1, MAX_TX_IO,
};
use scruple::pow::RandomXEngine;
use scruple::types::{Block, OutPoint, Output, Transaction, TxAuth};
use zeroize::Zeroizing;

struct Miner {
    pk: [u8; 83],
    sk: Zeroizing<Vec<u8>>,
    addr: Hash32,
}

fn miner() -> Miner {
    let (pk, sk) = generate_keypair_from_seed([0x11; 32]);
    Miner {
        addr: address_hash_from_pubkey(&pk),
        pk,
        sk,
    }
}

/// Spend `op` (owned by `m`) into `outputs` plus change back to `m`, paying `fee`.
fn spend(
    chain: &ChainState,
    m: &Miner,
    op: OutPoint,
    mut outputs: Vec<Output>,
    fee: u64,
) -> Transaction {
    let utxo = chain.get_utxo(&op).unwrap();
    let sent: u64 = outputs.iter().map(|o| o.amount).sum();
    outputs.push(Output::new_v1(m.addr, utxo.output.amount - sent - fee));
    outputs.sort();
    let mut tx = Transaction {
        coinbase_height: None,
        inputs: vec![op],
        outputs,
        auth: Vec::new(),
    };
    let sig = sign_message(&m.sk, &tx.sighash(&[utxo])).unwrap();
    tx.auth = vec![TxAuth::single_sig(m.pk, sig)];
    tx
}

/// Devnet with minimum difficulty and a back-dated genesis so blocks can be timestamped at the
/// target spacing (keeps LWMA from ramping difficulty while the test mines in a tight loop).
fn devnet() -> NetworkParams {
    let mut params = NetworkParams::for_network(Network::Devnet);
    params.initial_target_bits = 0x207f_ffff;
    params.max_target_bits = 0x207f_ffff;
    params.genesis_timestamp = now_unix_secs() - 100 * params.target_block_time_secs;
    params
}

fn solve(chain: &ChainState, block: &mut Block, seed: Hash32, pow: &mut RandomXEngine) {
    let height = chain.height() + 1;
    block.header.timestamp =
        chain.params.genesis_timestamp + height * chain.params.target_block_time_secs;
    block.header.merkle_root = Block::compute_merkle_root(&block.transactions);
    while !pow.verify_header(seed, &block.header).unwrap() {
        block.header.nonce = block.header.nonce.wrapping_add(1);
    }
}

thread_local! {
    /// The votes every template in this test casts (each test runs on its own thread).
    static VOTES: RefCell<[LocalVote; SLOTS]> = RefCell::default();
}

fn set_vote(slot: usize, vote: LocalVote) {
    VOTES.with(|v| v.borrow_mut()[slot] = vote);
}

/// The bundle paying just `receiver`.
fn single(receiver: &Output) -> Bundle {
    Bundle::new(vec![receiver.clone()]).unwrap()
}

/// An upvote on the bundle paying just `receiver`.
fn up(receiver: &Output) -> LocalVote {
    LocalVote::Up(single(receiver).id())
}

/// The node's template paying `(version, addr)` and casting the test's votes.
fn template(chain: &ChainState, version: u8, addr: Hash32) -> (Block, Hash32, u64) {
    let opts = TemplateOptions {
        votes: VOTES.with(|v| v.borrow().clone()),
        merge_mine: None,
    };
    chain
        .try_build_block_template_with(version, addr, &opts)
        .unwrap()
}

/// Mine the node's own template (including its treasury tx) paying `(version, addr)`.
fn mine_to(chain: &mut ChainState, version: u8, addr: Hash32, pow: &mut RandomXEngine) {
    let (mut block, seed, _) = template(chain, version, addr);
    solve(chain, &mut block, seed, pow);
    chain.add_block(block, pow).unwrap();
}

fn mine(chain: &mut ChainState, m: &Miner, pow: &mut RandomXEngine) {
    mine_to(chain, ADDR_VERSION_SQISIGN_L1, m.addr, pow);
}

/// The votes and events logged for the last added block.
fn logged(chain: &mut ChainState) -> (String, Vec<String>) {
    let mut reports = chain.take_block_reports();
    assert_eq!(reports.len(), 1);
    let r = reports.remove(0);
    assert_eq!((r.height, r.hash), (chain.height(), chain.tip_hash()));
    (r.votes, r.events)
}

/// What each active block did, checking that every slot's coins are accounted for after each one.
fn history(chain: &ChainState) -> Vec<BlockHistory> {
    let state = chain.drivechain_state().unwrap_or_default();
    let blocks: Vec<BlockHistory> = (0..=chain.height())
        .map(|h| chain.drivechain_history_at(h).unwrap())
        .collect();
    let mut owed = [0u64; SLOTS];
    for (h, b) in blocks.iter().enumerate() {
        for e in &b.events {
            let total = |b: &Bundle, bond: &Option<Output>| {
                b.total() + bond.as_ref().map_or(0, |o| o.amount)
            };
            match &e.kind {
                EventKind::Approved { bundle, bond, .. } => {
                    owed[e.slot as usize] += total(bundle, bond)
                }
                EventKind::Paid { bundle, bond } => owed[e.slot as usize] -= total(bundle, bond),
                _ => {}
            }
        }
        for (slot, t) in b.totals.iter().enumerate() {
            assert_eq!(
                t.deposited + t.bonds,
                t.paid + t.bonds_returned + t.balance + owed[slot],
                "height {h} slot {slot}"
            );
        }
    }
    for (slot, s) in state.slots.iter().enumerate() {
        assert_eq!(blocks.last().unwrap().totals[slot].balance, s.balance);
    }
    blocks
}

/// `(height, slot, kind)` of every event so far.
fn event_list(chain: &ChainState) -> Vec<(u64, u8, &'static str)> {
    (0..)
        .zip(history(chain))
        .flat_map(|(h, b)| {
            b.events
                .into_iter()
                .map(move |e| (h, e.slot, e.kind.name()))
        })
        .collect()
}

/// Mine the node's template with its treasury tx left out. It pays no fee, so the coinbase still
/// adds up.
fn mine_skipping_treasury(chain: &mut ChainState, m: &Miner, pow: &mut RandomXEngine) {
    let treasury = chain.drivechain_state().unwrap().treasury.unwrap();
    let (mut block, seed, _) = template(chain, ADDR_VERSION_SQISIGN_L1, m.addr);
    block
        .transactions
        .retain(|tx| !tx.inputs.contains(&treasury));
    solve(chain, &mut block, seed, pow);
    chain.add_block(block, pow).unwrap();
}

fn coinbase_op(height: u64) -> OutPoint {
    OutPoint {
        height,
        tx_index: 0,
        out_index: 0,
    }
}

/// Mine a block whose transactions are the template's plus `extra`, with the coinbase fixed up.
fn mine_with(
    chain: &mut ChainState,
    m: &Miner,
    extra: Vec<Transaction>,
    pow: &mut RandomXEngine,
) -> Block {
    let (mut block, seed, height) = template(chain, ADDR_VERSION_SQISIGN_L1, m.addr);
    block.transactions.extend(extra);
    let mut fees = 0;
    for tx in &block.transactions[1..] {
        let inp: u64 = tx
            .inputs
            .iter()
            .map(|op| chain.get_utxo(op).unwrap().output.amount)
            .sum();
        fees += inp - tx.outputs.iter().map(|o| o.amount).sum::<u64>();
    }
    block.transactions[0] =
        Transaction::new_coinbase(height, m.addr, scruple::params::BLOCK_REWARD + fees);
    solve(chain, &mut block, seed, pow);
    block
}

#[test]
fn drivechain_full_lifecycle_on_devnet() {
    let params = devnet();
    assert_eq!(
        (params.drivechain_period, params.drivechain_threshold),
        (20, 10)
    );
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(params);
    let m = miner();

    // Heights 1..=3: plain blocks; drivechain is active with no treasury yet.
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let st = chain.drivechain_state();
    assert!(
        st.is_none(),
        "no drivechain state until the treasury is funded"
    );

    // Height 4: bootstrap the treasury with a normal relayed tx paying the initial state address.
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow);
    let st = chain.drivechain_state().unwrap();
    let treasury = st.treasury.expect("treasury bootstrapped");
    assert_eq!(
        logged(&mut chain),
        (String::new(), vec!["treasury created".to_string()])
    );
    assert_eq!(treasury.height, 4);
    assert_eq!(chain.get_utxo(&treasury).unwrap().output.amount, 10_000);

    // Height 5: deposit 1 XSL into slot 2 (a coinbase paid straight to the deposit address).
    let depo = TaggedKey::Deposit {
        slot: 2,
        dest: [0xd5; DEST_LEN],
        fee: 0,
    };
    chain.drivechain_register(depo.output(None));
    mine_to(
        &mut chain,
        ADDR_VERSION_MULTISIG_SQISIGN_L1,
        depo.address(),
        &mut pow,
    );

    // Height 6: propose paying 0.4 XSL from slot 2 to `receiver`, funded with a 200k-grain output.
    let receiver = Output::new_v1([0xee; 32], 40_000_000);
    let cand = TaggedKey::Withdraw {
        slot: 2,
        receiver: receiver.clone(),
        fee: 0,
    };
    chain.drivechain_register(cand.output(None));
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![Output::new_v2(cand.address(), 200_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow);
    // The proposal output is sitting in the UTXO set; nothing else moved the treasury yet.
    assert_eq!(chain.drivechain_state().unwrap().treasury, Some(treasury));

    // Height 7: deposit (coinbase@5) matures and the proposal (height 6) is confirmed:
    // both included.
    set_vote(2, up(&receiver));
    mine(&mut chain, &m, &mut pow);
    let st = chain.drivechain_state().unwrap();
    let id = hex::encode(single(&receiver).id());
    let (votes, events) = logged(&mut chain);
    assert_eq!(votes, format!("2:up:{}..(1/10)", &id[..12]));
    let dest = "d5".repeat(DEST_LEN);
    assert_eq!(
        events[0],
        format!("deposit: slot=2 amount=100000000 dest={dest}")
    );
    assert!(events[1].starts_with(&format!(
        "peg-out proposal included: slot=2 bundle={id} total=40000000 pays="
    )));
    assert_eq!(events.len(), 2);
    // The deposit plus the proposal's bond.
    assert_eq!(st.slots[2].balance, 100_000_000 + 200_000);
    let c = &st.slots[2].candidates[0];
    assert_eq!(c.bundle, single(&receiver));
    assert_eq!(
        c.votes, 1,
        "proposal counts as the first vote; votes apply before it"
    );
    let treasury_utxo = chain.get_utxo(&st.treasury.unwrap()).unwrap();
    assert_eq!(treasury_utxo.output.amount, 10_000 + 100_000_000 + 200_000);
    assert_eq!(treasury_utxo.output.addr_hash, st.treasury_address());

    // Spending a candidate output outside the treasury tx is rejected by the mempool...
    let cand_op = chain.utxos_for_addresses(&[cand.address()]);
    assert!(cand_op.is_empty(), "included");

    // Heights 8..=16: upvote every block up to the threshold.
    while chain.height() < 16 {
        mine(&mut chain, &m, &mut pow);
    }
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[2].candidates[0].votes, 1 + 9);
    assert!(chain.utxos_for_addresses(&[receiver.addr_hash]).is_empty());

    assert_eq!(
        logged(&mut chain),
        (format!("2:up:{}..(10/10)", &id[..12]), vec![])
    );

    // Height 17: the peg-out is approved at once, and must be paid by the treasury tx.
    mine(&mut chain, &m, &mut pow);
    let (votes, events) = logged(&mut chain);
    assert_eq!((votes.as_str(), events.len()), ("", 1));
    assert!(events[0].starts_with(&format!("peg-out paid: slot=2 bundle={id} ")));
    let st = chain.drivechain_state().unwrap();
    assert!(st.slots[2].candidates.is_empty());
    assert_eq!(st.slots[2].balance, 60_200_000);
    let paid = chain.utxos_for_addresses(&[receiver.addr_hash]);
    assert_eq!(paid.len(), 1);
    assert_eq!(paid[0].1.output, receiver);
    let treasury_utxo = chain.get_utxo(&st.treasury.unwrap()).unwrap();
    assert_eq!(treasury_utxo.output.amount, 10_000 + 60_200_000);

    let blocks = history(&chain);
    assert!(blocks[4].treasury_created);
    assert_eq!(
        event_list(&chain),
        [
            (7, 2, "deposit"),
            (7, 2, "proposed"),
            (17, 2, "approved"),
            (17, 2, "paid"),
        ]
    );
    let paid = &blocks[17].events[1];
    let tx = chain.get_block_by_height(17).unwrap().transactions[1].txid();
    assert_eq!(paid.txid, Some(tx));
    assert_eq!(blocks[17].events[0].txid, None);
    assert_eq!(
        blocks[17].totals[2],
        SlotTotals {
            balance: 60_200_000,
            deposits: 1,
            deposited: 100_000_000,
            proposals: 1,
            bonds: 200_000,
            payouts: 1,
            paid: 40_000_000,
            bonds_returned: 0,
            dropped: 0,
        }
    );
    for (h, block) in (7u32..).zip(&blocks[7..17]) {
        let v = &block.votes[..];
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].cast, Cast::Up(single(&receiver).id()));
        assert_eq!(v[0].tally, [(single(&receiver).id(), h - 6)]);
    }
    assert!(blocks[17].votes.is_empty());
}

#[test]
fn drivechain_invalid_treasury_movements_and_zero_vote_candidates() {
    let params = devnet();
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(params);
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4

    // Proposal funded at h5, included at h6.
    let cand = TaggedKey::Withdraw {
        slot: 0,
        receiver: Output::new_v1([0xab; 32], 1_000),
        fee: 0,
    };
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![Output::new_v2(cand.address(), 200_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h5
    let cand_op = chain.utxos_for_addresses(&[cand.address()])[0].0;

    // A block spending the candidate output outside the treasury tx is consensus-invalid.
    let utxo = chain.get_utxo(&cand_op).unwrap();
    let mut thief = Transaction {
        coinbase_height: None,
        inputs: vec![cand_op],
        outputs: vec![Output::new_v1(m.addr, utxo.output.amount)],
        auth: Vec::new(),
    };
    thief.auth = vec![cand.sign_auth(&thief.sighash(&[utxo])).unwrap()];
    let bad = mine_with(&mut chain, &m, vec![thief.clone()], &mut pow);
    match chain.add_block(bad, &mut pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("outside the treasury tx"), "{e}"),
        other => panic!("expected drivechain rejection, got {other:?}"),
    }
    assert!(chain.add_to_mempool(thief).is_err());

    let TaggedKey::Withdraw { receiver, .. } = &cand else {
        unreachable!()
    };
    chain.drivechain_register(cand.output(None));
    set_vote(0, up(receiver));
    mine(&mut chain, &m, &mut pow); // h6: included, votes = 1
    set_vote(0, LocalVote::Abstain);
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[0].candidates[0].votes, 1);

    // Treasury movements that don't commit to a valid next state make the block invalid, and
    // none of them is accepted by the mempool.
    let treasury_op = st.treasury.unwrap();
    let treasury_utxo = chain.get_utxo(&treasury_op).unwrap();
    let mut theft = Transaction {
        coinbase_height: None,
        inputs: vec![treasury_op],
        outputs: vec![Output::new_v1(m.addr, treasury_utxo.output.amount)],
        auth: Vec::new(),
    };
    theft.auth = vec![st
        .committed_key()
        .sign_auth(&theft.sighash(&[treasury_utxo]))
        .unwrap()];
    match chain.add_to_mempool(theft.clone()) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("drivechain"), "{e}"),
        other => panic!("expected mempool rejection, got {other:?}"),
    }
    let bad = mine_with(&mut chain, &m, vec![theft], &mut pow);
    match chain.add_block(bad, &mut pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("new treasury must be"), "{e}"),
        other => panic!("expected treasury theft rejection, got {other:?}"),
    }

    set_vote(0, up(receiver));
    let corrupt_template = |chain: &mut ChainState,
                            pow: &mut RandomXEngine,
                            f: &dyn Fn(&mut Output)|
     -> Result<(u64, bool), ChainError> {
        let (mut block, seed, _) = template(chain, ADDR_VERSION_SQISIGN_L1, m.addr);
        let ttx = &mut block.transactions[1];
        assert!(ttx.inputs.contains(&treasury_op));
        f(ttx
            .outputs
            .iter_mut()
            .find(|o| o.addr_version == ADDR_VERSION_MULTISIG_SQISIGN_L1)
            .unwrap());
        assert!(chain.add_to_mempool(ttx.clone()).is_err());
        solve(chain, &mut block, seed, pow);
        chain.add_block(block, pow)
    };
    // Committing to a state no vote combination produces.
    match corrupt_template(&mut chain, &mut pow, &|o| o.addr_hash = [0x77; 32]) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("no vote combination"), "{e}"),
        other => panic!("expected vote-grind rejection, got {other:?}"),
    }
    // Skimming one grain off the treasury.
    match corrupt_template(&mut chain, &mut pow, &|o| o.amount -= 1) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("new treasury must be"), "{e}"),
        other => panic!("expected treasury amount rejection, got {other:?}"),
    }

    // Downvotes floor the candidate at 0; it keeps its place until it is KICK_AGE blocks old.
    set_vote(0, LocalVote::Down);
    mine(&mut chain, &m, &mut pow); // h7: 1 -> 0
    mine(&mut chain, &m, &mut pow); // h8: stays 0
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[0].candidates[0].votes, 0);

    // Two more proposals for the slot are included next to it, each in a block that upvotes it.
    let rival_receiver = Output::new_v1([0xcd; 32], 2_000);
    let rival = TaggedKey::Withdraw {
        slot: 0,
        receiver: rival_receiver.clone(),
        fee: 0,
    };
    let filler_receiver = Output::new_v1([0xce; 32], 2_500);
    let filler = TaggedKey::Withdraw {
        slot: 0,
        receiver: filler_receiver.clone(),
        fee: 0,
    };
    chain.drivechain_register(rival.output(None));
    chain.drivechain_register(filler.output(None));
    let tx = spend(
        &chain,
        &m,
        coinbase_op(3),
        vec![
            Output::new_v2(rival.address(), 200_000),
            Output::new_v2(filler.address(), 200_000),
        ],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h9: funded
    set_vote(0, up(&rival_receiver));
    mine(&mut chain, &m, &mut pow); // h10: only the rival is included
    let st = chain.drivechain_state().unwrap();
    let votes: Vec<(u32, u64)> = st.slots[0]
        .candidates
        .iter()
        .map(|c| (c.votes, c.height))
        .collect();
    assert_eq!(votes, [(0, 6), (1, 10)]);

    // A fourth one waits while the slot is full, and is not included with less than the bond.
    let last_receiver = Output::new_v1([0xef; 32], 3_000);
    let third = TaggedKey::Withdraw {
        slot: 0,
        receiver: last_receiver.clone(),
        fee: 0,
    };
    let cheap = TaggedKey::Withdraw {
        slot: 1,
        receiver: last_receiver.clone(),
        fee: 0,
    };
    chain.drivechain_register(third.output(None));
    chain.drivechain_register(cheap.output(None));
    let tx = spend(
        &chain,
        &m,
        coinbase_op(4),
        vec![
            Output::new_v2(third.address(), 200_000),
            Output::new_v2(cheap.address(), 9_999),
        ],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    set_vote(0, up(&filler_receiver));
    mine(&mut chain, &m, &mut pow); // h11: funded, and the filler included
    set_vote(0, up(&last_receiver));
    set_vote(1, up(&last_receiver));
    mine(&mut chain, &m, &mut pow); // h12: upvoted, but no room or not enough bond
    let st = chain.drivechain_state().unwrap();
    let votes: Vec<(u32, u64)> = st.slots[0]
        .candidates
        .iter()
        .map(|c| (c.votes, c.height))
        .collect();
    // Including the filler downvoted the rival; failing to include the last one did nothing.
    assert_eq!(votes, [(0, 6), (0, 10), (1, 11)]);
    set_vote(0, up(&rival_receiver));
    while chain.height() < 15 {
        mine(&mut chain, &m, &mut pow);
    }
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[0].candidates.len(), 3);
    assert_eq!(chain.utxos_for_addresses(&[third.address()]).len(), 1);

    // h16: the first candidate is at 0 and 10 blocks old, so it is kicked and the fourth takes
    // its place in the same block. Upvoting the rival kept the others at 0.
    set_vote(0, up(&last_receiver));
    mine(&mut chain, &m, &mut pow);
    let st = chain.drivechain_state().unwrap();
    let mut live: Vec<(u64, u32)> = st.slots[0]
        .candidates
        .iter()
        .map(|c| (c.bundle.total(), c.votes))
        .collect();
    live.sort();
    assert_eq!(live, [(2_000, 3 - 1), (2_500, 0), (3_000, 1)]);
    assert!(st.slots[1].candidates.is_empty());
    assert_eq!(chain.utxos_for_addresses(&[cheap.address()]).len(), 1);
    // Every included bond went to slot 0.
    assert_eq!(st.slots[0].balance, 4 * 200_000);
}

#[test]
fn drivechain_state_follows_reorgs() {
    let params = devnet();
    let mut pow = RandomXEngine::new();
    let mut a = ChainState::new_in_memory(params);
    let mut b = ChainState::new_in_memory(params);
    let m = miner();
    let depo = TaggedKey::Deposit {
        slot: 1,
        dest: [0x42; DEST_LEN],
        fee: 0,
    };

    // Shared history: h1..h3 plain, h4 bootstrap, h5 deposit coinbase, h6 plain.
    for _ in 0..3 {
        mine(&mut a, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &a,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    a.add_to_mempool(tx).unwrap();
    mine(&mut a, &m, &mut pow);
    mine_to(
        &mut a,
        ADDR_VERSION_MULTISIG_SQISIGN_L1,
        depo.address(),
        &mut pow,
    );
    mine(&mut a, &m, &mut pow);
    for h in 1..=6 {
        b.add_block(a.get_block_by_height(h).unwrap(), &mut pow)
            .unwrap();
    }
    let treasury_h4 = a.drivechain_state().unwrap().treasury.unwrap();

    // `a` includes the deposit at h7; `b` ignores it and builds a longer branch.
    a.drivechain_register(depo.output(None));
    mine(&mut a, &m, &mut pow);
    assert_eq!(a.drivechain_state().unwrap().slots[1].balance, 100_000_000);
    assert_eq!(event_list(&a), [(7, 1, "deposit")]);
    let lost = a.tip_hash();
    mine(&mut b, &m, &mut pow);
    mine(&mut b, &m, &mut pow);

    for h in 7..=8 {
        a.add_block(b.get_block_by_height(h).unwrap(), &mut pow)
            .unwrap();
        // The side block reports nothing until the reorg connects it.
        let heights: Vec<u64> = a.take_block_reports().iter().map(|r| r.height).collect();
        assert_eq!(heights, if h == 7 { vec![] } else { vec![7, 8] });
    }
    assert_eq!(a.tip_hash(), b.tip_hash());
    let st = a.drivechain_state().unwrap();
    assert_eq!(st, b.drivechain_state().unwrap());
    assert_eq!(st.slots[1].balance, 0);
    assert_eq!(st.treasury, Some(treasury_h4));
    // The history forgets the losing branch.
    assert_eq!(event_list(&a), []);
    assert_eq!(history(&a), history(&b));
    assert_eq!(a.active_height_of(&lost), None);

    // The deposit output is unspent again on the winning branch and gets included next block.
    mine(&mut a, &m, &mut pow);
    assert_eq!(a.drivechain_state().unwrap().slots[1].balance, 100_000_000);
    assert_eq!(event_list(&a), [(9, 1, "deposit")]);
}

#[test]
fn drivechain_announcements_let_any_miner_include_outputs() {
    let params = devnet();
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(params);
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4

    // Fund a proposal and a deposit; this node's miner was never told their fake keys.
    let receiver = Output::new_v1([0xab; 32], 1_000);
    let cand = TaggedKey::Withdraw {
        slot: 1,
        receiver: receiver.clone(),
        fee: 0,
    };
    let depo = TaggedKey::Deposit {
        slot: 3,
        dest: [0xd3; DEST_LEN],
        fee: 0,
    };
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![
            Output::new_v2(cand.address(), 200_000),
            Output::new_v2(depo.address(), 1_000_000),
        ],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h5
    mine(&mut chain, &m, &mut pow); // h6: nothing included without the keys
    assert_eq!(
        chain
            .utxos_for_addresses(&[cand.address(), depo.address()])
            .len(),
        2
    );

    // Paying plain `K` is invalid outside announcements, in the mempool and in blocks.
    let k_addr = address_hash_from_pubkey(&scruple::drivechain::treasury_key().0);
    let to_k = spend(
        &chain,
        &m,
        coinbase_op(3),
        vec![Output::new_v1(k_addr, 10_000)],
        5_000,
    );
    assert!(chain.add_to_mempool(to_k.clone()).is_err());
    let bad = mine_with(&mut chain, &m, vec![to_k], &mut pow);
    match chain.add_block(bad, &mut pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("plain treasury key"), "{e}"),
        other => panic!("expected plain-K rejection, got {other:?}"),
    }

    // The announcement spends both tagged outputs to plain `K`, revealing their keys.
    let inputs: Vec<_> = chain
        .utxos_for_addresses(&[cand.address(), depo.address()])
        .into_iter()
        .map(|(op, u)| {
            let k = if u.output.addr_hash == cand.address() {
                cand.clone()
            } else {
                depo.clone()
            };
            (op, u, k.output(None))
        })
        .collect();
    let ann = scruple::drivechain::build_announcement(&inputs).unwrap();
    let mut keys: Vec<TaggedKey> = scruple::drivechain::announced_keys(&ann)
        .unwrap()
        .iter()
        .flat_map(|o| o.keys().to_vec())
        .collect();
    keys.sort_by_key(|k| k.to_key());
    let mut expected = vec![cand.clone(), depo.clone()];
    expected.sort_by_key(|k| k.to_key());
    assert_eq!(keys, expected);

    // It is consensus-invalid in a block...
    let bad = mine_with(&mut chain, &m, vec![ann.clone()], &mut pow);
    match chain.add_block(bad, &mut pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("drivechain"), "{e}"),
        other => panic!("expected drivechain rejection, got {other:?}"),
    }

    // ...but relayed by the mempool, and the miner replaces it with its treasury tx.
    chain.add_to_mempool(ann.clone()).unwrap();
    let (block, _, _) = template(&chain, ADDR_VERSION_SQISIGN_L1, m.addr);
    assert!(!block.transactions.contains(&ann));
    mine(&mut chain, &m, &mut pow); // h7
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[3].balance, 1_000_000);
    assert!(chain.utxos_for_addresses(&[depo.address()]).is_empty());
    assert!(
        !chain.mempool_contains(&ann.txid()),
        "conflicting announcement evicted"
    );
    // The deposit was included without a vote, but not the proposal.
    assert!(st.slots[1].candidates.is_empty());

    // Announced on its own, the proposal waits until a miner upvotes that very bundle.
    let inputs: Vec<_> = chain
        .utxos_for_addresses(&[cand.address()])
        .into_iter()
        .map(|(op, u)| (op, u, cand.output(None)))
        .collect();
    assert_eq!(inputs.len(), 1);
    let ann = scruple::drivechain::build_announcement(&inputs).unwrap();
    chain.add_to_mempool(ann.clone()).unwrap();
    let other = Output::new_v1([0xab; 32], 1_001);
    for vote in [LocalVote::Abstain, LocalVote::Down, up(&other)] {
        set_vote(1, vote);
        mine(&mut chain, &m, &mut pow); // h8..=h10
        assert!(chain.drivechain_state().unwrap().slots[1]
            .candidates
            .is_empty());
        assert!(chain.mempool_contains(&ann.txid()));
    }
    set_vote(1, up(&receiver));
    mine(&mut chain, &m, &mut pow); // h11
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[1].candidates[0].bundle, single(&receiver));
    assert_eq!(st.slots[1].candidates[0].votes, 1);
    assert_eq!(st.slots[1].balance, 200_000);
    assert!(chain.utxos_for_addresses(&[cand.address()]).is_empty());
    assert!(!chain.mempool_contains(&ann.txid()));
}

#[test]
fn drivechain_refund_path_lets_the_creator_take_back_outputs_not_yet_included() {
    use scruple::drivechain::{build_announcement, build_refund};
    let params = devnet();
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(params);
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4

    // Two proposals paying `1-of-3 {K, DC_W, P}` for the creator's key `P`.
    let (p_pk, p_sk) = generate_keypair_from_seed([0x22; 32]);
    let secrets = vec![(p_pk, p_sk)];
    let refunded = TaggedKey::Withdraw {
        slot: 0,
        receiver: Output::new_v1([0xa1; 32], 1_000),
        fee: 0,
    }
    .output(Some(p_pk));
    let kept = TaggedKey::Withdraw {
        slot: 1,
        receiver: Output::new_v1([0xa2; 32], 1_000),
        fee: 0,
    }
    .output(Some(p_pk));
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![
            Output::new_v2(refunded.address(), 200_000),
            Output::new_v2(kept.address(), 200_000),
        ],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h5
    let utxo_of = |chain: &ChainState, o: &scruple::drivechain::TaggedOutput| {
        let (op, u) = chain.utxos_for_addresses(&[o.address()]).remove(0);
        (op, u, o.clone())
    };

    // Signing with `K` still only works inside the treasury tx.
    let (op, u, _) = utxo_of(&chain, &refunded);
    let mut thief = Transaction {
        coinbase_height: None,
        inputs: vec![op],
        outputs: vec![Output::new_v1(m.addr, u.output.amount)],
        auth: Vec::new(),
    };
    thief.auth = vec![refunded.sign_auth(&thief.sighash(&[u])).unwrap()];
    assert!(chain.add_to_mempool(thief.clone()).is_err());
    let bad = mine_with(&mut chain, &m, vec![thief], &mut pow);
    match chain.add_block(bad, &mut pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("outside the treasury tx"), "{e}"),
        other => panic!("expected drivechain rejection, got {other:?}"),
    }

    // The creator's refund is relayed, and a miner that would include the output leaves it alone.
    chain.drivechain_register(refunded.clone());
    let dest = Output::new_v1([0xde; 32], 0);
    let refund = build_refund(&[utxo_of(&chain, &refunded)], &secrets, dest.clone(), 1).unwrap();
    chain.add_to_mempool(refund).unwrap();

    // The other proposal is announced and included as usual, with its refund key.
    let ann = build_announcement(&[utxo_of(&chain, &kept)]).unwrap();
    chain.add_to_mempool(ann).unwrap();
    set_vote(0, up(&Output::new_v1([0xa1; 32], 1_000)));
    set_vote(1, up(&Output::new_v1([0xa2; 32], 1_000)));
    mine(&mut chain, &m, &mut pow); // h6

    let st = chain.drivechain_state().unwrap();
    assert!(st.slots[0].candidates.is_empty());
    assert_eq!(st.slots[1].candidates.len(), 1);
    assert_eq!(st.slots[1].balance, 200_000);
    assert!(chain
        .utxos_for_addresses(&[refunded.address(), kept.address()])
        .is_empty());
    let paid = chain.utxos_for_addresses(&[dest.addr_hash]);
    assert_eq!(paid.len(), 1);
    assert!(paid[0].1.output.amount > 18_000);
    let got = &history(&chain)[6].events;
    let refund = got.iter().find(|e| e.slot == 0).unwrap();
    assert_eq!(
        refund.kind,
        EventKind::Refunded {
            what: Refunded::Proposal(refunded.bundle().unwrap()),
            amount: 200_000,
            outpoint: op,
        }
    );
    assert_eq!(event_list(&chain).len(), 2);
}

#[test]
fn drivechain_state_survives_a_restart() {
    let params = devnet();
    let dir = std::env::temp_dir().join(format!(
        "scruple_dc_restart_{}_{}",
        std::process::id(),
        now_unix_secs()
    ));
    let m = miner();
    let mut pow = RandomXEngine::new();
    let receiver = Output::new_v1([0xee; 32], 1_000);
    let cand = TaggedKey::Withdraw {
        slot: 4,
        receiver: receiver.clone(),
        fee: 0,
    };
    let before = {
        let mut chain = ChainState::open(params, &dir, &mut pow).unwrap();
        for _ in 0..3 {
            mine(&mut chain, &m, &mut pow);
        }
        let bootstrap = initial_state().treasury_address();
        let tx = spend(
            &chain,
            &m,
            coinbase_op(1),
            vec![
                Output::new_v2(bootstrap, 10_000),
                Output::new_v2(cand.address(), 200_000),
            ],
            5_000,
        );
        chain.add_to_mempool(tx).unwrap();
        mine(&mut chain, &m, &mut pow); // h4: treasury and proposal funded
        chain.drivechain_register(cand.output(None));
        set_vote(4, up(&receiver));
        mine(&mut chain, &m, &mut pow); // h5: included
        mine(&mut chain, &m, &mut pow); // h6: upvoted
        chain.drivechain_state().unwrap()
    };
    assert_eq!(before.slots[4].candidates[0].votes, 2);

    // Reopened from disk, the node has the same state and keeps applying votes on top of it.
    let mut chain = ChainState::open(params, &dir, &mut pow).unwrap();
    assert_eq!(chain.drivechain_state().unwrap(), before);
    assert_eq!(event_list(&chain), [(5, 4, "proposed")]);
    set_vote(4, up(&receiver));
    mine(&mut chain, &m, &mut pow);
    assert_eq!(
        chain.drivechain_state().unwrap().slots[4].candidates[0].votes,
        3
    );
    drop(chain);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Bootstrap the treasury (h4) and, from `first` on, have a 0.4 XSL peg-out from slot 2 voted up
/// to the threshold at h16, so that h17 approves it. Returns its receiver.
fn approved_peg_out(chain: &mut ChainState, m: &Miner, pow: &mut RandomXEngine) -> Output {
    for _ in 0..3 {
        mine(chain, m, pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        chain,
        m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(chain, m, pow); // h4
    let depo = TaggedKey::Deposit {
        slot: 2,
        dest: [0xd5; DEST_LEN],
        fee: 0,
    };
    chain.drivechain_register(depo.output(None));
    mine_to(chain, ADDR_VERSION_MULTISIG_SQISIGN_L1, depo.address(), pow); // h5
    let receiver = Output::new_v1([0xee; 32], 40_000_000);
    let cand = TaggedKey::Withdraw {
        slot: 2,
        receiver: receiver.clone(),
        fee: 0,
    };
    chain.drivechain_register(cand.output(None));
    let tx = spend(
        chain,
        m,
        coinbase_op(2),
        vec![Output::new_v2(cand.address(), 200_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(chain, m, pow); // h6
    set_vote(2, up(&receiver));
    while chain.height() < 16 {
        mine(chain, m, pow);
    }
    set_vote(2, LocalVote::Abstain);
    assert_eq!(
        chain.drivechain_state().unwrap().slots[2].candidates[0].votes,
        10
    );
    receiver
}

/// A named change to a treasury tx's outputs.
type Tamper<'a> = (&'a str, &'a dyn Fn(&mut Vec<Output>));

#[test]
fn peg_outs_are_approved_at_the_threshold_even_without_a_treasury_tx() {
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(devnet());
    let m = miner();
    let receiver = approved_peg_out(&mut chain, &m, &mut pow);
    let treasury = chain.drivechain_state().unwrap().treasury.unwrap();

    // h17 doesn't move the treasury, yet the winner is approved and owed: its amount leaves the
    // slot balance and it is no longer a candidate.
    mine_skipping_treasury(&mut chain, &m, &mut pow);
    let (_, events) = logged(&mut chain);
    assert_eq!(events.len(), 1);
    assert!(events[0].starts_with("peg-out approved, to be paid by the next treasury tx: slot=2"));
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.treasury, Some(treasury));
    assert!(st.slots[2].candidates.is_empty());
    assert_eq!(
        st.owed,
        vec![Owed {
            slot: 2,
            bundle: single(&receiver),
            bond: None,
        }]
    );
    assert_eq!(st.slots[2].balance, 100_200_000 - 40_000_000);
    assert!(chain.utxos_for_addresses(&[receiver.addr_hash]).is_empty());

    // A treasury tx must pay what is owed, exactly.
    let tampered =
        |chain: &mut ChainState, pow: &mut RandomXEngine, f: &dyn Fn(&mut Vec<Output>)| {
            let (mut block, seed, _) = template(chain, ADDR_VERSION_SQISIGN_L1, m.addr);
            let ttx = block
                .transactions
                .iter_mut()
                .find(|tx| tx.inputs.contains(&treasury))
                .expect("the template pays what is owed");
            assert!(ttx.outputs.contains(&receiver));
            f(&mut ttx.outputs);
            ttx.outputs.sort();
            solve(chain, &mut block, seed, pow);
            chain.add_block(block, pow)
        };
    let treasury_out = |outs: &mut Vec<Output>| -> usize {
        outs.iter()
            .position(|o| o.addr_version == ADDR_VERSION_MULTISIG_SQISIGN_L1)
            .unwrap()
    };
    let cases: [Tamper; 3] = [
        ("keep it in the treasury", &|outs| {
            outs.retain(|o| *o != receiver);
            let t = treasury_out(outs);
            outs[t].amount += receiver.amount;
        }),
        ("underpay it", &|outs| {
            let p = outs.iter().position(|o| *o == receiver).unwrap();
            outs[p].amount -= 1;
            let t = treasury_out(outs);
            outs[t].amount += 1;
        }),
        ("redirect it", &|outs| {
            let p = outs.iter().position(|o| *o == receiver).unwrap();
            outs[p].addr_hash = [0x99; 32];
        }),
    ];
    for (what, f) in cases {
        match tampered(&mut chain, &mut pow, f) {
            Err(ChainError::InvalidTx(e)) => assert!(e.contains("not paid"), "{what}: {e}"),
            other => panic!("{what}: expected rejection, got {other:?}"),
        }
    }

    // Stalling longer changes nothing: the debt waits for the next treasury tx, which pays it.
    for _ in 0..6 {
        mine_skipping_treasury(&mut chain, &m, &mut pow);
        assert!(logged(&mut chain).1.is_empty(), "only logged once");
    }
    assert_eq!(chain.drivechain_state().unwrap().owed.len(), 1);
    mine(&mut chain, &m, &mut pow); // h24
    assert!(logged(&mut chain).1[0].starts_with("peg-out paid: slot=2"));
    let st = chain.drivechain_state().unwrap();
    assert!(st.owed.is_empty());
    assert_eq!(st.slots[2].balance, 60_200_000);
    let paid = chain.utxos_for_addresses(&[receiver.addr_hash]);
    assert_eq!(paid.len(), 1);
    assert_eq!(paid[0].1.output, receiver);
    let treasury_utxo = chain.get_utxo(&st.treasury.unwrap()).unwrap();
    assert_eq!(treasury_utxo.output.amount, 10_000 + 60_200_000);
    assert_eq!(treasury_utxo.output.addr_hash, st.treasury_address());
    assert_eq!(
        event_list(&chain)[2..],
        [(17, 2, "approved"), (24, 2, "paid")]
    );
}

#[test]
fn stale_candidates_are_kicked_without_a_treasury_tx() {
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(devnet());
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4
    let receiver = Output::new_v1([0xab; 32], 15_000);
    let cand = TaggedKey::Withdraw {
        slot: 0,
        receiver: receiver.clone(),
        fee: 0,
    };
    chain.drivechain_register(cand.output(None));
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![Output::new_v2(cand.address(), 150_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h5: funded
    set_vote(0, up(&receiver));
    mine(&mut chain, &m, &mut pow); // h6: included with 1 vote
    set_vote(0, LocalVote::Down);
    mine(&mut chain, &m, &mut pow); // h7: down to 0
    set_vote(0, LocalVote::Abstain);
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[0].candidates[0].votes, 0);
    let treasury = st.treasury;

    // Nothing to vote or include: these blocks carry no treasury tx, yet the candidate is dropped
    // at height 6 + KICK_AGE all the same.
    while chain.height() < 15 {
        mine(&mut chain, &m, &mut pow);
    }
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.treasury, treasury, "no treasury tx so far");
    assert_eq!(st.slots[0].candidates.len(), 1, "15 < 6 + KICK_AGE");
    mine(&mut chain, &m, &mut pow); // h16
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.treasury, treasury, "still no treasury tx");
    assert!(st.slots[0].candidates.is_empty());
    assert_eq!(st.slots[0].balance, 150_000, "the bond stays in the slot");
    assert_eq!(event_list(&chain), [(6, 0, "proposed"), (16, 0, "dropped")]);
    assert_eq!(history(&chain)[7].votes[0].cast, Cast::Down);
    assert_eq!(history(&chain)[8].votes[0].cast, Cast::Abstain);
}

#[test]
fn bundled_peg_outs_are_announced_voted_and_paid_together() {
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(devnet());
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4
    let depo = TaggedKey::Deposit {
        slot: 2,
        dest: [0xd5; DEST_LEN],
        fee: 0,
    };
    chain.drivechain_register(depo.output(None));
    mine_to(
        &mut chain,
        ADDR_VERSION_MULTISIG_SQISIGN_L1,
        depo.address(),
        &mut pow,
    ); // h5

    // h6: fund a bundle of three receivers, with a refund key to get the bond back, without
    // registering it with this miner.
    let (refund_key, _) = generate_keypair_from_seed([0x55; 32]);
    let receivers = vec![
        Output::new_v1([0xe1; 32], 10_000_000),
        Output::new_v2([0xe2; 32], 20_000_000),
        Output::new_v1([0xe3; 32], 5_000_000),
    ];
    let bundle = Bundle::new(receivers.clone()).unwrap();
    let out = TaggedOutput::withdraw(2, &bundle, Some(refund_key));
    assert_eq!(out.keys().len(), 3);
    let bond = Output::new_v1(address_hash_from_pubkey(&refund_key), 200_000);
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![Output::new_v2(out.address(), 200_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h6
    assert!(chain.drivechain_state().unwrap().slots[2]
        .candidates
        .is_empty());

    // h7: its announcement reveals all three keys, and the miner includes it as one candidate.
    let inputs: Vec<_> = chain
        .utxos_for_addresses(&[out.address()])
        .into_iter()
        .map(|(op, u)| (op, u, out.clone()))
        .collect();
    let ann = scruple::drivechain::build_announcement(&inputs).unwrap();
    assert_eq!(
        scruple::drivechain::announced_keys(&ann).unwrap(),
        vec![out.clone()]
    );
    chain.add_to_mempool(ann).unwrap();
    set_vote(2, LocalVote::Up(bundle.id()));
    mine(&mut chain, &m, &mut pow); // h7
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[2].candidates.len(), 1);
    assert_eq!(st.slots[2].candidates[0].bundle, bundle);
    // The bond is in the slot balance, and the candidate remembers whom to pay it back to.
    assert_eq!(st.slots[2].candidates[0].bond, Some(bond.clone()));
    assert_eq!(st.slots[2].balance, 100_200_000);

    // Upvoting the bundle id (which doesn't cover the bond) approves the whole bundle once
    // at the threshold, and the treasury tx of the next block pays every receiver and the bond back.
    while chain.height() < 16 {
        mine(&mut chain, &m, &mut pow);
    }
    set_vote(2, LocalVote::Abstain);
    assert_eq!(
        chain.drivechain_state().unwrap().slots[2].candidates[0].votes,
        10
    );
    mine(&mut chain, &m, &mut pow); // h17
    let st = chain.drivechain_state().unwrap();
    assert!(st.owed.is_empty());
    assert!(st.slots[2].candidates.is_empty());
    assert_eq!(st.slots[2].balance, 100_200_000 - 35_000_000 - 200_000);
    for r in receivers.iter().chain([&bond]) {
        let paid = chain.utxos_for_addresses(&[r.addr_hash]);
        assert_eq!(paid.len(), 1);
        assert_eq!(paid[0].1.output, *r);
    }
}

#[test]
fn late_proposals_get_a_full_window_and_hopeless_ones_are_kicked() {
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(devnet());
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let bootstrap = initial_state().treasury_address();
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![Output::new_v2(bootstrap, 10_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4
    let propose = |chain: &mut ChainState, receiver: &Output, coinbase: u64| {
        let cand = TaggedKey::Withdraw {
            slot: 0,
            receiver: receiver.clone(),
            fee: 0,
        };
        chain.drivechain_register(cand.output(None));
        let tx = spend(
            chain,
            &m,
            coinbase_op(coinbase),
            vec![Output::new_v2(cand.address(), 150_000)],
            5_000,
        );
        chain.add_to_mempool(tx).unwrap();
    };

    // Included at h6 and never voted on again: it keeps its first vote, so it isn't stale, but
    // after h17 its window has 8 blocks left (h18..=h25), not enough for the 9 votes it lacks.
    let ignored = Output::new_v1([0xab; 32], 15_000);
    propose(&mut chain, &ignored, 2);
    mine(&mut chain, &m, &mut pow); // h5: funded
    set_vote(0, up(&ignored));
    mine(&mut chain, &m, &mut pow); // h6: included
    set_vote(0, LocalVote::Abstain);
    while chain.height() < 16 {
        mine(&mut chain, &m, &mut pow);
    }
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[0].candidates.len(), 1);
    assert_eq!(
        (
            st.slots[0].candidates[0].votes,
            st.slots[0].candidates[0].height
        ),
        (1, 6)
    );
    let treasury = st.treasury;
    assert_eq!(logged(&mut chain), ("0:abstain".to_string(), vec![]));
    mine(&mut chain, &m, &mut pow); // h17
    let (_, events) = logged(&mut chain);
    assert_eq!(events.len(), 1);
    assert!(events[0].starts_with("peg-out dropped, can't reach the threshold anymore: slot=0"));
    let st = chain.drivechain_state().unwrap();
    assert!(st.slots[0].candidates.is_empty());
    assert_eq!(st.treasury, treasury, "kicked without a treasury tx");

    // Included at h19, right before a multiple of the window length: its votes keep counting past
    // it, and it is paid right after reaching the threshold at h28.
    let late = Output::new_v1([0xcd; 32], 20_000);
    propose(&mut chain, &late, 3);
    mine(&mut chain, &m, &mut pow); // h18: funded
    set_vote(0, up(&late));
    mine(&mut chain, &m, &mut pow); // h19: included
    while chain.height() < 28 {
        mine(&mut chain, &m, &mut pow);
    }
    let st = chain.drivechain_state().unwrap();
    assert_eq!(
        (
            st.slots[0].candidates[0].votes,
            st.slots[0].candidates[0].height
        ),
        (10, 19)
    );
    assert!(chain.utxos_for_addresses(&[late.addr_hash]).is_empty());
    mine(&mut chain, &m, &mut pow); // h29
    let paid = chain.utxos_for_addresses(&[late.addr_hash]);
    assert_eq!(paid.len(), 1);
    assert_eq!(paid[0].1.output, late);
    let st = chain.drivechain_state().unwrap();
    assert!(st.slots[0].candidates.is_empty() && st.owed.is_empty());
    assert_eq!(st.slots[0].balance, 2 * 150_000 - 20_000);
    assert!(chain.utxos_for_addresses(&[ignored.addr_hash]).is_empty());
}

#[test]
fn only_one_output_is_included_per_bundle_so_the_others_can_be_refunded() {
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(devnet());
    let m = miner();
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let receiver = Output::new_v1([0xab; 32], 15_000);
    let cand = TaggedKey::Withdraw {
        slot: 0,
        receiver: receiver.clone(),
        fee: 0,
    };
    // The same bundle proposed by two people, one of them twice.
    let (pk1, _) = generate_keypair_from_seed([0x21; 32]);
    let (pk2, sk2) = generate_keypair_from_seed([0x22; 32]);
    let outs = [cand.output(Some(pk1)), cand.output(Some(pk2))];
    let tx = spend(
        &chain,
        &m,
        coinbase_op(1),
        vec![
            Output::new_v2(initial_state().treasury_address(), 10_000),
            Output::new_v2(outs[0].address(), 150_000),
            Output::new_v2(outs[1].address(), 160_000),
            Output::new_v2(outs[1].address(), 170_000),
        ],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h4: funded
    for o in &outs {
        chain.drivechain_register(o.clone());
    }
    assert_eq!(chain.drivechain_pending().unwrap().len(), 3);

    set_vote(0, up(&receiver));
    mine(&mut chain, &m, &mut pow); // h5: one is included
    mine(&mut chain, &m, &mut pow); // h6: upvoted, and the others still wait
    let st = chain.drivechain_state().unwrap();
    assert_eq!(st.slots[0].candidates.len(), 1);
    assert_eq!(st.slots[0].candidates[0].votes, 2);
    let bond = st.slots[0].candidates[0].bond.clone().unwrap();
    assert_eq!(st.slots[0].balance, bond.amount);
    let left = chain.drivechain_pending().unwrap();
    assert_eq!(left.len(), 2);

    // One that was not included can still be taken back.
    let mine_back = left.iter().find(|p| p.output == outs[1]).unwrap();
    let refund = scruple::drivechain::build_refund(
        &[(
            mine_back.outpoint,
            mine_back.utxo.clone(),
            mine_back.output.clone(),
        )],
        &[(pk2, sk2)],
        Output::new_v1([0xde; 32], 0),
        1,
    )
    .unwrap();
    chain.add_to_mempool(refund).unwrap();
    assert_eq!(chain.drivechain_pending().unwrap().len(), 1);
    mine(&mut chain, &m, &mut pow); // h7
    assert_eq!(chain.utxos_for_addresses(&[[0xde; 32]]).len(), 1);
}

// ---------------------------------------------------------------------------------------------
// Malicious miners. The blocks below have valid proof of work, and unless noted otherwise their
// txs are properly signed and their amounts add up, so only the drivechain rules can reject them.
// ---------------------------------------------------------------------------------------------

/// The drivechain state at the tip, once there is a treasury.
fn state(chain: &ChainState) -> DrivechainState {
    chain.drivechain_state().unwrap()
}

/// The confirmed outputs paying `o`.
fn outputs_of(chain: &ChainState, o: &TaggedOutput) -> Vec<(OutPoint, TaggedOutput)> {
    chain
        .utxos_for_addresses(&[o.address()])
        .into_iter()
        .map(|(op, _)| (op, o.clone()))
        .collect()
}

/// Spend `inputs` to `outputs`, everything sorted and signed with the public key `K`.
fn sign_with_k(
    chain: &ChainState,
    mut inputs: Vec<(OutPoint, TaggedOutput)>,
    mut outputs: Vec<Output>,
) -> Transaction {
    inputs.sort_by_key(|(op, _)| *op);
    outputs.sort();
    let spent: Vec<_> = inputs
        .iter()
        .map(|(op, _)| chain.get_utxo(op).unwrap())
        .collect();
    let mut tx = Transaction {
        coinbase_height: None,
        inputs: inputs.iter().map(|(op, _)| *op).collect(),
        outputs,
        auth: Vec::new(),
    };
    let sighash = tx.sighash(&spent);
    for (_, o) in &inputs {
        if !tx.auth.iter().any(|a| a.addr_hash() == o.address()) {
            tx.auth.push(o.sign_auth(&sighash).unwrap());
        }
    }
    tx.auth.sort_by_key(|a| (a.addr_version(), a.addr_hash()));
    tx
}

/// A treasury tx that also spends `inputs`, pays `payouts` and leaves everything else in a new
/// treasury committing to `next`, whatever the rules say about any of it.
fn forged_treasury_tx(
    chain: &ChainState,
    inputs: &[(OutPoint, TaggedOutput)],
    payouts: &[Output],
    next: &DrivechainState,
) -> Transaction {
    let st = state(chain);
    let mut all = vec![(st.treasury.unwrap(), st.committed_key().output(None))];
    all.extend(inputs.iter().cloned());
    let total: u64 = all
        .iter()
        .map(|(op, _)| chain.get_utxo(op).unwrap().output.amount)
        .sum();
    let paid: u64 = payouts.iter().map(|o| o.amount).sum();
    let mut outputs = payouts.to_vec();
    outputs.push(Output::new_v2(next.treasury_address(), total - paid));
    sign_with_k(chain, all, outputs)
}

/// A solved block on the tip of `chain` with just a coinbase and `txs`, keeping their fees.
fn block_with(
    chain: &ChainState,
    m: &Miner,
    txs: Vec<Transaction>,
    pow: &mut RandomXEngine,
) -> Block {
    let (mut block, seed, height) = template(chain, ADDR_VERSION_SQISIGN_L1, m.addr);
    let spent: u64 = txs
        .iter()
        .flat_map(|tx| &tx.inputs)
        .map(|op| chain.get_utxo(op).unwrap().output.amount)
        .sum();
    let paid: u64 = txs
        .iter()
        .flat_map(|tx| &tx.outputs)
        .map(|o| o.amount)
        .sum();
    let reward = scruple::params::BLOCK_REWARD + spent - paid;
    block.transactions = vec![Transaction::new_coinbase(height, m.addr, reward)];
    block.transactions.extend(txs);
    solve(chain, &mut block, seed, pow);
    block
}

/// Offer a malicious miner's `block` to the node, which must reject it with an error containing
/// `reason`, remember that, refuse to build on it and be otherwise left as it was.
fn assert_rejected(
    chain: &mut ChainState,
    m: &Miner,
    what: &str,
    block: Block,
    reason: &str,
    pow: &mut RandomXEngine,
) {
    let snapshot = |c: &ChainState| {
        let treasury = c.drivechain_state().and_then(|s| s.treasury);
        (
            (c.height(), c.tip_hash(), c.best_header_hash()),
            c.drivechain_state(),
            treasury.map(|op| c.get_utxo(&op).unwrap()),
            c.drivechain_history_at(c.height()).unwrap(),
        )
    };
    let before = snapshot(chain);
    let hash = block.header.block_hash();
    match chain.add_block(block.clone(), pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains(reason), "{what}: {e}"),
        other => panic!("{what}: expected a rejection, got {other:?}"),
    }
    assert!(chain.is_header_invalid(&hash), "{what}");
    match chain.add_block(block, pow) {
        Err(ChainError::InvalidBlock(e)) => assert!(e.contains("marked invalid"), "{what}: {e}"),
        other => panic!("{what}: expected it to stay invalid, got {other:?}"),
    }
    let mut child = block_with(chain, m, vec![], pow);
    child.header.prev_hash = hash;
    match chain.add_block(child, pow) {
        Err(ChainError::InvalidBlock(e)) => assert!(e.contains("ancestor"), "{what}: {e}"),
        other => panic!("{what}: expected its child to be invalid, got {other:?}"),
    }
    assert_eq!(snapshot(chain), before, "{what}");
}

/// Sync a new node with the active chain of `chain`. It never sees the attacks, and must end up
/// with the same drivechain.
fn assert_unaffected(chain: &ChainState, pow: &mut RandomXEngine) {
    let mut fresh = ChainState::new_in_memory(chain.params);
    for h in 1..=chain.height() {
        fresh
            .add_block(chain.get_block_by_height(h).unwrap(), pow)
            .unwrap();
    }
    assert_eq!(fresh.tip_hash(), chain.tip_hash());
    assert_eq!(fresh.drivechain_state(), chain.drivechain_state());
    assert_eq!(history(&fresh), history(chain));
}

/// Mine up to h4, which has a tx creating the treasury and paying `outputs`.
fn bootstrapped(m: &Miner, mut outputs: Vec<Output>, pow: &mut RandomXEngine) -> ChainState {
    let mut chain = ChainState::new_in_memory(devnet());
    for _ in 0..3 {
        mine(&mut chain, m, pow);
    }
    outputs.push(Output::new_v2(initial_state().treasury_address(), 10_000));
    let tx = spend(&chain, m, coinbase_op(1), outputs, 5_000);
    let block = block_with(&chain, m, vec![tx], pow);
    chain.add_block(block, pow).unwrap();
    assert!(state(&chain).treasury.is_some());
    chain
}

fn deposit(slot: u8, dest: u8) -> TaggedOutput {
    TaggedKey::Deposit {
        slot,
        dest: [dest; DEST_LEN],
        fee: 0,
    }
    .output(None)
}

fn proposal(slot: u8, receiver: &Output) -> TaggedOutput {
    TaggedOutput::withdraw(slot, &single(receiver), None)
}

/// `receiver`'s bundle as a candidate freshly included at `height`.
fn candidate(receiver: &Output, height: u64) -> Candidate {
    Candidate {
        bundle: single(receiver),
        votes: 1,
        height,
        bond: None,
    }
}

#[test]
fn state_hashes_matching_no_votes_are_rejected_after_grinding_every_combination() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    let receiver = |slot: usize, i: usize| Output::new_v1([(16 * slot + i) as u8; 32], 1_000);
    let proposals: Vec<TaggedOutput> = (0..SLOTS)
        .flat_map(|slot| (0..MAX_CANDIDATES).map(move |i| proposal(slot as u8, &receiver(slot, i))))
        .collect();
    let funding = proposals
        .iter()
        .map(|o| Output::new_v2(o.address(), PROPOSAL_BOND))
        .collect();
    let mut chain = bootstrapped(&m, funding, &mut pow);
    for o in proposals {
        chain.drivechain_register(o);
    }
    // Fill `slots` with 3 candidates each, one per slot and block.
    let fill = |chain: &mut ChainState, slots: std::ops::Range<usize>, pow: &mut RandomXEngine| {
        for i in 0..MAX_CANDIDATES {
            for slot in slots.clone() {
                set_vote(slot, up(&receiver(slot, i)));
            }
            mine(chain, &m, pow);
        }
        for slot in slots {
            set_vote(slot, LocalVote::Abstain);
            let votes: Vec<u32> = state(chain).slots[slot]
                .candidates
                .iter()
                .map(|c| c.votes)
                .collect();
            assert_eq!(votes, [0, 0, 1]);
        }
    };
    // The state after upvoting the last candidate of every slot, the last combination tried.
    let upvoted = |base: &DrivechainState| {
        let mut s = base.clone();
        for c in s.slots.iter_mut().filter_map(|s| s.candidates.last_mut()) {
            c.votes += 1;
        }
        s
    };

    // Two full slots are 25 combinations, enough to try many forgeries quickly.
    fill(&mut chain, 0..2, &mut pow); // h5..=h7
    let voted = upvoted(&state(&chain));
    let change = |f: &dyn Fn(&mut DrivechainState)| {
        let mut s = voted.clone();
        f(&mut s);
        s
    };
    let forgeries = [
        (
            "two upvotes at once",
            change(&|s| s.slots[1].candidates[2].votes += 1),
        ),
        (
            "upvotes on two rivals",
            change(&|s| s.slots[0].candidates[0].votes += 1),
        ),
        (
            "an upvote that doesn't downvote the rivals",
            change(&|s| {
                s.slots[0].candidates[0].votes = 1;
                s.slots[0].candidates[2].votes = 1;
            }),
        ),
        (
            "a candidate already at the threshold",
            change(&|s| s.slots[1].candidates[1].votes = 10),
        ),
        (
            "a rival erased",
            change(&|s| drop(s.slots[1].candidates.remove(0))),
        ),
        (
            "candidates reordered",
            change(&|s| s.slots[1].candidates.swap(0, 1)),
        ),
        (
            "a candidate given a newer window",
            change(&|s| s.slots[0].candidates[2].height += 1),
        ),
        (
            "a candidate redirected",
            change(&|s| {
                let c = &mut s.slots[0].candidates[2];
                c.bundle = single(&Output::new_v1([0x99; 32], 1_000));
            }),
        ),
        (
            "a balance made up",
            change(&|s| s.slots[0].balance += 1_000_000),
        ),
        (
            "coins moved between slots",
            change(&|s| {
                s.slots[0].balance -= 1;
                s.slots[1].balance += 1;
            }),
        ),
        ("a wiped state", initial_state()),
    ];
    for (what, next) in &forgeries {
        let tx = forged_treasury_tx(&chain, &[], &[], next);
        let block = block_with(&chain, &m, vec![tx], &mut pow);
        assert_rejected(&mut chain, &m, what, block, "no vote combination", &mut pow);
    }

    // With every slot full a treasury tx could have cast any of 5^6 vote combinations. Nodes go
    // through all of them for a hash that is not even of a state...
    fill(&mut chain, 2..SLOTS, &mut pow); // h8..=h10
    let base = state(&chain);
    let voted = upvoted(&base);
    let own = (base.treasury.unwrap(), base.committed_key().output(None));
    let mut outputs = forged_treasury_tx(&chain, &[], &[], &voted).outputs;
    outputs[0].addr_hash = [0x77; 32];
    let tx = sign_with_k(&chain, vec![own], outputs);
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    let reason = "no vote combination";
    assert_rejected(&mut chain, &m, "garbage", block, reason, &mut pow);

    // ...and still find the honest votes, up to the very last combination.
    let honest = forged_treasury_tx(&chain, &[], &[], &voted);
    let block = block_with(&chain, &m, vec![honest], &mut pow);
    chain.add_block(block, &mut pow).unwrap(); // h11
    assert_eq!(state(&chain).slots, voted.slots);
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn broken_deposits_are_rejected_and_the_coins_can_still_be_deposited() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    let depo = deposit(1, 0xd1);
    let bad_slot = deposit(SLOTS as u8, 0xd1);
    // A key set of a deposit key and `K`, plus a second deposit key.
    let double = {
        let mut keys = vec![
            scruple::drivechain::treasury_key().0,
            depo.keys()[0].to_key(),
            deposit(2, 0xd1).keys()[0].to_key(),
        ];
        keys.sort();
        keys
    };
    let double_addr = scruple::crypto::multisig_address_hash(1, &double).unwrap();
    let decoy = initial_state();
    let mut chain = bootstrapped(
        &m,
        vec![
            Output::new_v2(depo.address(), 1_000_000),
            Output::new_v2(bad_slot.address(), 1_000_000),
            Output::new_v2(double_addr, 1_000_000),
        ],
        &mut pow,
    );
    // Not the treasury: that is the first output that ever paid this address.
    let tx = spend(
        &chain,
        &m,
        coinbase_op(2),
        vec![Output::new_v2(decoy.treasury_address(), 1_000_000)],
        5_000,
    );
    chain.add_to_mempool(tx).unwrap();
    mine(&mut chain, &m, &mut pow); // h5
    let base = state(&chain);
    let treasury = (base.treasury.unwrap(), base.committed_key().output(None));
    let good = outputs_of(&chain, &depo);
    let credit = |slot: usize, amount: u64| {
        let mut s = base.clone();
        s.slots[slot].balance += amount;
        s
    };

    // Crediting the deposit wrongly, with all its coins in the treasury.
    for (what, next) in [
        ("credited to another slot", credit(0, 1_000_000)),
        ("credited twice", credit(1, 2_000_000)),
        ("credited short", credit(1, 999_999)),
        ("not credited", base.clone()),
    ] {
        let tx = forged_treasury_tx(&chain, &good, &[], &next);
        let block = block_with(&chain, &m, vec![tx], &mut pow);
        assert_rejected(&mut chain, &m, what, block, "no vote combination", &mut pow);
    }

    let mut decoys = outputs_of(&chain, &decoy.stat_key().output(None));
    decoys.retain(|(op, _)| *op != treasury.0);
    assert_eq!(decoys.len(), 1);
    let new_treasury =
        |amount: u64| Output::new_v2(credit(1, 1_000_000).treasury_address(), amount);
    let with_deposit = vec![treasury.clone(), good[0].clone()];
    let pocketed = Output::new_v1(m.addr, 1_000_000);
    let cases = [
        (
            "a deposit credited but kept as a fee",
            vec![sign_with_k(
                &chain,
                with_deposit.clone(),
                vec![new_treasury(10_000)],
            )],
            "new treasury must be",
        ),
        (
            "a deposit credited but paid to the miner",
            vec![sign_with_k(
                &chain,
                with_deposit,
                vec![new_treasury(10_000), pocketed.clone()],
            )],
            "exactly one non-payout output",
        ),
        (
            "a deposit that does not exist",
            vec![sign_with_k(
                &chain,
                vec![treasury.clone()],
                vec![new_treasury(10_000)],
            )],
            "no vote combination",
        ),
        (
            "a deposit stolen without moving the treasury",
            vec![sign_with_k(&chain, good.clone(), vec![pocketed.clone()])],
            "outside the treasury tx",
        ),
        (
            "a deposit stolen next to an honest-looking treasury tx",
            vec![
                forged_treasury_tx(&chain, &[], &[], &base),
                sign_with_k(&chain, good.clone(), vec![pocketed]),
            ],
            "outside the treasury tx",
        ),
        (
            "a deposit into a slot that does not exist",
            vec![forged_treasury_tx(
                &chain,
                &outputs_of(&chain, &bad_slot),
                &[],
                &credit(1, 1_000_000),
            )],
            "not a deposit or a peg-out candidate",
        ),
        (
            "a decoy treasury as a deposit",
            vec![forged_treasury_tx(
                &chain,
                &decoys,
                &[],
                &credit(1, 1_000_000),
            )],
            "not a deposit or a peg-out candidate",
        ),
    ];
    for (what, txs, reason) in cases {
        let block = block_with(&chain, &m, txs, &mut pow);
        assert_rejected(&mut chain, &m, what, block, reason, &mut pow);
    }

    // An ordinary coin as a deposit.
    let coin = coinbase_op(3);
    let coin_utxo = chain.get_utxo(&coin).unwrap();
    let mut tx = Transaction {
        coinbase_height: None,
        inputs: vec![coin, treasury.0],
        outputs: vec![Output::new_v2(
            credit(1, coin_utxo.output.amount).treasury_address(),
            10_000 + coin_utxo.output.amount,
        )],
        auth: Vec::new(),
    };
    assert!(tx.inputs[0] < tx.inputs[1]);
    let sighash = tx.sighash(&[coin_utxo, chain.get_utxo(&treasury.0).unwrap()]);
    tx.auth = vec![
        TxAuth::single_sig(m.pk, sign_message(&m.sk, &sighash).unwrap()),
        treasury.1.sign_auth(&sighash).unwrap(),
    ];
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    assert_rejected(
        &mut chain,
        &m,
        "an ordinary coin as a deposit",
        block,
        "not a deposit or a peg-out candidate",
        &mut pow,
    );

    // Two deposit keys in one output, ambiguous between two slots.
    let (double_op, double_utxo) = chain.utxos_for_addresses(&[double_addr]).remove(0);
    let mut spent = vec![
        (treasury.0, chain.get_utxo(&treasury.0).unwrap()),
        (double_op, double_utxo),
    ];
    spent.sort_by_key(|(op, _)| *op);
    let mut tx = Transaction {
        coinbase_height: None,
        inputs: spent.iter().map(|(op, _)| *op).collect(),
        outputs: vec![new_treasury(1_010_000)],
        auth: Vec::new(),
    };
    let spent: Vec<_> = spent.into_iter().map(|(_, u)| u).collect();
    let sighash = tx.sighash(&spent);
    let (k, k_sk) = scruple::drivechain::treasury_key();
    let k_idx = double.iter().position(|p| p == k).unwrap() as u8;
    let sig = sign_message(k_sk, &sighash).unwrap();
    tx.auth = vec![
        TxAuth::multisig(1, double, vec![(k_idx, sig)]),
        treasury.1.sign_auth(&sighash).unwrap(),
    ];
    tx.auth.sort_by_key(|a| (a.addr_version(), a.addr_hash()));
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    assert_rejected(
        &mut chain,
        &m,
        "an output with two deposit keys",
        block,
        "not a deposit or a peg-out candidate",
        &mut pow,
    );

    // The drivechain rules hold for this one, but its signature is of another tx.
    let mut tx = forged_treasury_tx(&chain, &good, &[], &credit(1, 1_000_000));
    tx.auth = forged_treasury_tx(&chain, &good, &[], &base).auth;
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    assert_rejected(
        &mut chain,
        &m,
        "a deposit with a bad signature",
        block,
        "verification failed",
        &mut pow,
    );

    // After all that, an honest miner includes the deposit.
    chain.drivechain_register(depo);
    mine(&mut chain, &m, &mut pow); // h6
    assert_eq!(state(&chain).slots, credit(1, 1_000_000).slots);

    // And it can't be included again.
    let replay = chain.get_block_by_height(6).unwrap().transactions[1].clone();
    let (mut block, seed, height) = template(&chain, ADDR_VERSION_SQISIGN_L1, m.addr);
    block.transactions = vec![
        Transaction::new_coinbase(height, m.addr, scruple::params::BLOCK_REWARD),
        replay,
    ];
    solve(&chain, &mut block, seed, &mut pow);
    assert_rejected(
        &mut chain,
        &m,
        "a replayed treasury tx",
        block,
        "already-spent",
        &mut pow,
    );
    mine(&mut chain, &m, &mut pow);
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn broken_peg_out_candidates_are_rejected_and_do_not_disturb_the_live_ones() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    let live: Vec<Output> = (1..=3u8)
        .map(|b| Output::new_v1([b; 32], 1_000 + u64::from(b)))
        .collect();
    let fresh = Output::new_v1([0xf1; 32], 5_000);
    let other = Output::new_v1([0xf2; 32], 5_000);
    let cheap = Output::new_v1([0xf3; 32], 5_000);
    let mut funding: Vec<Output> = live
        .iter()
        // The first one is funded twice, to try to include it again while live.
        .chain([&live[0], &fresh, &other])
        .flat_map(|r| [proposal(0, r), proposal(1, r)])
        .map(|o| Output::new_v2(o.address(), PROPOSAL_BOND))
        .collect();
    funding.push(Output::new_v2(
        proposal(1, &cheap).address(),
        PROPOSAL_BOND - 1,
    ));
    let mut chain = bootstrapped(&m, funding, &mut pow);
    for r in &live {
        chain.drivechain_register(proposal(0, r));
    }
    // Slot 0 gets full (h5..=h7), slot 1 only has the first one (h8).
    for r in &live {
        set_vote(0, up(r));
        mine(&mut chain, &m, &mut pow);
    }
    set_vote(0, LocalVote::Abstain);
    chain.drivechain_register(proposal(1, &live[0]));
    set_vote(1, up(&live[0]));
    mine(&mut chain, &m, &mut pow);
    set_vote(1, LocalVote::Abstain);
    let base = state(&chain);
    let counts: Vec<usize> = base.slots.iter().map(|s| s.candidates.len()).collect();
    assert_eq!(counts, [3, 1, 0, 0, 0, 0]);

    let height = chain.height() + 1;
    // The state after including `new` in `slot`, with its first vote and its bonds.
    let include = |slot: usize, new: &[&Output], bonds: u64| {
        let mut s = base.clone();
        for c in s.slots[slot].candidates.iter_mut() {
            c.votes = c.votes.saturating_sub(1);
        }
        for r in new {
            s.slots[slot].candidates.push(candidate(r, height));
        }
        s.slots[slot].balance += bonds;
        s
    };
    let funded = |slot: u8, r: &Output| outputs_of(&chain, &proposal(slot, r))[0].clone();
    let good = include(1, &[&fresh], PROPOSAL_BOND);
    let change = |f: &dyn Fn(&mut DrivechainState)| {
        let mut s = good.clone();
        f(&mut s);
        s
    };
    let input = [funded(1, &fresh)];
    let grind = "no vote combination";
    type Case<'a> = (
        &'a str,
        Vec<(OutPoint, TaggedOutput)>,
        DrivechainState,
        &'a str,
    );
    let cases: Vec<Case> = vec![
        (
            "a candidate below the bond",
            vec![funded(1, &cheap)],
            include(1, &[&cheap], PROPOSAL_BOND - 1),
            "below the 100000-grain bond",
        ),
        (
            "a fourth candidate in a slot",
            vec![funded(0, &fresh)],
            include(0, &[&fresh], PROPOSAL_BOND),
            "no room",
        ),
        (
            "a candidate that is already live",
            vec![funded(1, &live[0])],
            include(1, &[&live[0]], PROPOSAL_BOND),
            "already live",
        ),
        (
            "two new candidates in one slot",
            vec![funded(1, &fresh), funded(1, &other)],
            include(1, &[&fresh, &other], 2 * PROPOSAL_BOND),
            "several new candidates",
        ),
        (
            "a candidate that starts with extra votes",
            input.to_vec(),
            change(&|s| s.slots[1].candidates[1].votes = 9),
            grind,
        ),
        (
            "a candidate that doesn't downvote its rival",
            input.to_vec(),
            change(&|s| s.slots[1].candidates[0].votes = 1),
            grind,
        ),
        (
            "a candidate with a window from the future",
            input.to_vec(),
            change(&|s| s.slots[1].candidates[1].height += 100),
            grind,
        ),
        (
            "a candidate paying more than its output says",
            input.to_vec(),
            change(&|s| {
                let r = Output::new_v1(fresh.addr_hash, fresh.amount + 1);
                s.slots[1].candidates[1].bundle = single(&r);
            }),
            grind,
        ),
        (
            "a candidate put in another slot",
            input.to_vec(),
            {
                let mut s = include(2, &[&fresh], PROPOSAL_BOND);
                s.slots[1] = base.slots[1].clone();
                s
            },
            grind,
        ),
        (
            "a candidate with its output spent but ignored",
            input.to_vec(),
            {
                let mut s = base.clone();
                s.slots[1].balance += PROPOSAL_BOND;
                s
            },
            grind,
        ),
        (
            "a bond not credited to the slot",
            input.to_vec(),
            include(1, &[&fresh], 0),
            grind,
        ),
        (
            "a candidate without an output proposing it",
            vec![],
            include(1, &[&fresh], 0),
            grind,
        ),
    ];
    let blocks: Vec<(&str, Block, &str)> = cases
        .into_iter()
        .map(|(what, inputs, next, reason)| {
            let tx = forged_treasury_tx(&chain, &inputs, &[], &next);
            (what, block_with(&chain, &m, vec![tx], &mut pow), reason)
        })
        .collect();
    for (what, block, reason) in blocks {
        assert_rejected(&mut chain, &m, what, block, reason, &mut pow);
    }

    // The proposal is still there for an honest miner that votes for it.
    chain.drivechain_register(proposal(1, &fresh));
    set_vote(1, up(&fresh));
    mine(&mut chain, &m, &mut pow);
    assert_eq!(state(&chain).slots, good.slots);
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn invalid_and_duplicated_payouts_are_rejected_and_the_peg_out_is_paid_once() {
    let mut pow = RandomXEngine::new();
    let mut chain = ChainState::new_in_memory(devnet());
    let m = miner();
    let receiver = approved_peg_out(&mut chain, &m, &mut pow); // h16
    let id = single(&receiver).id();
    let thief = Output::new_v1([0x99; 32], receiver.amount);

    // h17 is the block that approves it and must pay it in its treasury tx, if it has one.
    let voted = state(&chain);
    let mut paid = voted.clone();
    paid.slots[2].candidates.clear();
    paid.slots[2].balance -= receiver.amount;
    let mut paid_twice = paid.clone();
    paid_twice.slots[2].balance -= receiver.amount;
    let halves = [
        Output::new_v1(receiver.addr_hash, receiver.amount / 2),
        Output::new_v1(receiver.addr_hash, receiver.amount / 2),
    ];
    let as_v2 = Output::new_v2(receiver.addr_hash, receiver.amount);
    let once = [receiver.clone()];
    let twice = [receiver.clone(), receiver.clone()];
    let extra = "exactly one non-payout output";
    let cases: Vec<(&str, &[Output], &DrivechainState, &str)> = vec![
        ("not paid, as if not approved", &[], &voted, "not paid"),
        ("debited but not paid", &[], &paid, "not paid"),
        (
            "paid to someone else",
            std::slice::from_ref(&thief),
            &paid,
            "not paid",
        ),
        (
            "paid to another address version",
            std::slice::from_ref(&as_v2),
            &paid,
            "not paid",
        ),
        ("paid in two halves", &halves, &paid, "not paid"),
        ("paid twice, debited once", &twice, &paid, extra),
        ("paid twice, debited twice", &twice, &paid_twice, extra),
        ("paid but not debited", &once, &voted, "no vote combination"),
        (
            "paid once, debited twice",
            &once,
            &paid_twice,
            "no vote combination",
        ),
    ];
    for (what, payouts, next, reason) in cases {
        let tx = forged_treasury_tx(&chain, &[], payouts, next);
        let block = block_with(&chain, &m, vec![tx], &mut pow);
        assert_rejected(&mut chain, &m, what, block, reason, &mut pow);
    }
    let with_thief = [receiver.clone(), thief.clone()];
    let tx = forged_treasury_tx(&chain, &[], &with_thief, &paid_twice);
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    assert_rejected(
        &mut chain,
        &m,
        "paid along with an unapproved one",
        block,
        extra,
        &mut pow,
    );

    // An honest block pays it.
    assert!(chain.utxos_for_addresses(&[receiver.addr_hash]).is_empty());
    mine(&mut chain, &m, &mut pow); // h17
    assert_eq!(state(&chain).slots, paid.slots);

    // Now that nothing is owed, nobody can pay it again, or anything else.
    let base = state(&chain);
    for (what, next) in [
        ("paid again, debited", {
            let mut s = base.clone();
            s.slots[2].balance -= receiver.amount;
            s
        }),
        ("paid again, not debited", base.clone()),
    ] {
        let tx = forged_treasury_tx(&chain, &[], &once, &next);
        let block = block_with(&chain, &m, vec![tx], &mut pow);
        assert_rejected(&mut chain, &m, what, block, extra, &mut pow);
    }
    for _ in 0..3 {
        mine(&mut chain, &m, &mut pow);
    }
    let got = chain.utxos_for_addresses(&[receiver.addr_hash, thief.addr_hash]);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].1.output, receiver);
    let payouts: Vec<(u64, Hash32)> = (0..)
        .zip(history(&chain))
        .flat_map(|(h, b)| b.events.into_iter().map(move |e| (h, e.kind)))
        .filter_map(|(h, k)| match k {
            EventKind::Paid { bundle, .. } => Some((h, bundle.id())),
            _ => None,
        })
        .collect();
    assert_eq!(payouts, [(17, id)]);
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn unapproved_and_unaffordable_peg_outs_are_not_paid() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    // Slot 0 gets nothing but the bond, slot 1 has plenty of coins of its own.
    let greedy = Output::new_v1([0xee; 32], PROPOSAL_BOND + 1);
    let mut chain = bootstrapped(
        &m,
        vec![
            Output::new_v2(proposal(0, &greedy).address(), PROPOSAL_BOND),
            Output::new_v2(deposit(1, 0xd1).address(), 50_000_000),
        ],
        &mut pow,
    );
    chain.drivechain_register(proposal(0, &greedy));
    chain.drivechain_register(deposit(1, 0xd1));
    set_vote(0, up(&greedy));
    while chain.height() < 13 {
        mine(&mut chain, &m, &mut pow); // included at h5
    }

    // Paying it out of the coins of slot 1, or leaving slot 0 as if it had been paid.
    let try_to_pay = |chain: &mut ChainState, pow: &mut RandomXEngine, votes: u32| {
        let base = state(chain);
        assert_eq!(base.slots[0].candidates[0].votes, votes);
        assert_eq!(base.slots[0].balance, PROPOSAL_BOND);
        let mut from_rival = base.clone();
        from_rival.slots[0].candidates.clear();
        from_rival.slots[1].balance -= greedy.amount;
        let mut overdrawn = base.clone();
        overdrawn.slots[0].candidates.clear();
        overdrawn.slots[0].balance = 0;
        for (what, next) in [("from slot 1", from_rival), ("overdrawn", overdrawn)] {
            let payout = std::slice::from_ref(&greedy);
            let tx = forged_treasury_tx(chain, &[], payout, &next);
            let block = block_with(chain, &m, vec![tx], pow);
            let reason = "exactly one non-payout output";
            assert_rejected(chain, &m, what, block, reason, pow);
        }
    };
    try_to_pay(&mut chain, &mut pow, 9); // one vote short
    mine(&mut chain, &m, &mut pow); // h14
    try_to_pay(&mut chain, &mut pow, 10); // enough votes, not enough balance

    // Without the balance it just waits, until its window is over at h25.
    set_vote(0, LocalVote::Abstain);
    while chain.height() < 24 {
        mine(&mut chain, &m, &mut pow);
    }
    try_to_pay(&mut chain, &mut pow, 10);
    mine(&mut chain, &m, &mut pow); // h25
    let st = state(&chain);
    assert!(st.slots[0].candidates.is_empty() && st.owed.is_empty());
    assert_eq!(st.slots[0].balance, PROPOSAL_BOND);
    assert_eq!(st.slots[1].balance, 50_000_000);
    assert!(chain.utxos_for_addresses(&[greedy.addr_hash]).is_empty());
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn a_heavier_branch_with_a_broken_treasury_tx_does_not_reorg_the_honest_chain() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    let depo = deposit(1, 0xd1);
    let funding = vec![Output::new_v2(depo.address(), 1_000_000)];
    let mut chain = bootstrapped(&m, funding, &mut pow); // h4
    mine(&mut chain, &m, &mut pow); // h5

    // The attacker's branch forks after h5. Its first block, h6, credits the deposit twice, and two
    // more are mined on top of it.
    let mut forged = state(&chain);
    forged.slots[1].balance += 2_000_000;
    let input = outputs_of(&chain, &depo);
    let tx = forged_treasury_tx(&chain, &input, &[], &forged);
    let mut branch = vec![block_with(&chain, &m, vec![tx], &mut pow)];

    // The honest chain gets one more block, which includes the deposit properly.
    chain.drivechain_register(depo);
    mine(&mut chain, &m, &mut pow); // h6
    let (honest_tip, honest_state) = (chain.tip_hash(), state(&chain));
    assert_eq!(honest_state.slots[1].balance, 1_000_000);

    // No node would give the attacker templates on top of an invalid block, so take empty ones
    // from a chain at the same height (with the same difficulty and seed) and move them. They pay
    // someone else, or they would be the honest blocks.
    let mut parallel = ChainState::new_in_memory(chain.params);
    for h in 1..=5 {
        let block = chain.get_block_by_height(h).unwrap();
        parallel.add_block(block, &mut pow).unwrap();
    }
    for _ in 7..=8 {
        mine_to(&mut parallel, ADDR_VERSION_SQISIGN_L1, [0xbb; 32], &mut pow);
        let (mut block, seed, _) = template(&parallel, ADDR_VERSION_SQISIGN_L1, [0xbb; 32]);
        block.header.prev_hash = branch.last().unwrap().header.block_hash();
        solve(&parallel, &mut block, seed, &mut pow);
        branch.push(block);
    }

    // Headers can't show what is wrong, so the node follows them and stages the first bodies
    // without validating them.
    for b in &branch {
        chain.add_header(b.header.clone(), &mut pow).unwrap();
    }
    assert_eq!(
        chain.best_header_hash(),
        branch[2].header.block_hash(),
        "the attacker's headers have more work"
    );
    assert_eq!(
        chain.add_block(branch[0].clone(), &mut pow).unwrap(),
        (6, false)
    );

    // The body that makes the branch heavier triggers the reorg, which fails half way.
    match chain.add_block(branch[1].clone(), &mut pow) {
        Err(ChainError::InvalidTx(e)) => assert!(e.contains("no vote combination"), "{e}"),
        other => panic!("expected the reorg to fail, got {other:?}"),
    }
    assert!(chain.is_header_invalid(&branch[0].header.block_hash()));
    for b in &branch {
        assert!(chain.add_block(b.clone(), &mut pow).is_err());
    }
    assert_eq!(chain.tip_hash(), honest_tip);
    assert_eq!(chain.best_header_hash(), honest_tip);
    assert_eq!(state(&chain), honest_state);
    assert_eq!(event_list(&chain), [(6, 1, "deposit")]);

    mine(&mut chain, &m, &mut pow); // h7
    assert_eq!(state(&chain), honest_state);
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn fees_go_to_the_miner_that_includes_the_deposit_or_pays_the_peg_out() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    let depo = |fee: u32| {
        TaggedKey::Deposit {
            slot: 1,
            dest: [0xd1; DEST_LEN],
            fee,
        }
        .output(None)
    };
    // 70,000 grains leave the slot, of which the first receiver gets 900 less.
    let receivers = [
        Output::new_v1([0xe1; 32], 40_000),
        Output::new_v1([0xe2; 32], 30_000),
    ];
    let bundle =
        Bundle::with_fees(vec![(receivers[0].clone(), 900), (receivers[1].clone(), 0)]).unwrap();
    let candidate = TaggedOutput::withdraw(1, &bundle, None);
    let mut chain = bootstrapped(
        &m,
        vec![
            Output::new_v2(depo(700).address(), 1_000_000),
            // Its fee takes it all.
            Output::new_v2(depo(6_000).address(), 6_000),
            Output::new_v2(candidate.address(), PROPOSAL_BOND),
        ],
        &mut pow,
    );
    let earned = |chain: &ChainState| {
        let block = chain.get_block_by_height(chain.height()).unwrap();
        block.transactions[0].outputs[0].amount - scruple::params::BLOCK_REWARD
    };
    // The same treasury tx leaving `amount` in the treasury, whatever it should be.
    let with_treasury = |chain: &ChainState, inputs: &[_], payouts: &[Output], next: &_, amount| {
        let st = state(chain);
        let mut all: Vec<(OutPoint, TaggedOutput)> = inputs.to_vec();
        all.push((st.treasury.unwrap(), st.committed_key().output(None)));
        let mut outputs = payouts.to_vec();
        let next: &DrivechainState = next;
        outputs.push(Output::new_v2(next.treasury_address(), amount));
        sign_with_k(chain, all, outputs)
    };

    // Miners can't take another fee than the depositor's, nor credit another amount.
    let base = state(&chain);
    let credit = |amount: u64| {
        let mut s = base.clone();
        s.slots[1].balance += amount;
        s
    };
    let input = outputs_of(&chain, &depo(700));
    let amount = "new treasury must be";
    for (what, credited, treasury, reason) in [
        ("fee too big", 999_300, 10_000 + 999_299, amount),
        (
            "bigger fee, credited less",
            900_000,
            10_000 + 900_000,
            amount,
        ),
        ("fee not taken", 999_300, 10_000 + 1_000_000, amount),
        ("fee waived", 1_000_000, 10_000 + 1_000_000, amount),
        (
            "fee credited",
            1_000_000,
            10_000 + 999_300,
            "no vote combination",
        ),
    ] {
        let tx = with_treasury(&chain, &input, &[], &credit(credited), treasury);
        let block = block_with(&chain, &m, vec![tx], &mut pow);
        assert_rejected(&mut chain, &m, what, block, reason, &mut pow);
    }
    let input = outputs_of(&chain, &depo(6_000));
    let tx = with_treasury(&chain, &input, &[], &base, 10_000);
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    let reason = "does not cover its fee";
    assert_rejected(&mut chain, &m, "all fee", block, reason, &mut pow);

    // An honest miner gets exactly the fee, and leaves the deposit that is all fee alone.
    for o in [depo(700), depo(6_000), candidate] {
        chain.drivechain_register(o);
    }
    set_vote(1, LocalVote::Up(bundle.id()));
    mine(&mut chain, &m, &mut pow); // h5
    assert_eq!(earned(&chain), 700);
    assert_eq!(state(&chain).slots[1].balance, 999_300 + PROPOSAL_BOND);
    assert_eq!(chain.drivechain_pending().unwrap().len(), 1);
    let deposited = history(&chain)[5].events.iter().find_map(|e| match e.kind {
        EventKind::Deposit { amount, fee, .. } => Some((amount, fee)),
        _ => None,
    });
    assert_eq!(deposited, Some((999_300, 700)));
    while chain.height() < 14 {
        mine(&mut chain, &m, &mut pow);
        assert_eq!(earned(&chain), 0, "voting earns nothing");
    }
    set_vote(1, LocalVote::Abstain);

    // h15 has to pay it: each receiver its amount minus its fee, and only the fee to the miner.
    let base = state(&chain);
    assert_eq!(base.slots[1].candidates[0].votes, 10);
    let mut next = base.clone();
    next.slots[1].candidates.clear();
    next.slots[1].balance -= 70_000;
    let before = chain
        .get_utxo(&base.treasury.unwrap())
        .unwrap()
        .output
        .amount;
    let net = Output::new_v1(receivers[0].addr_hash, 39_100);
    let less = Output::new_v1(receivers[0].addr_hash, 39_000);
    let other = receivers[1].clone();
    let honest = [net.clone(), other.clone()];
    let unpaid = "not paid";
    let cases: [(&str, [Output; 2], u64, &str); 4] = [
        (
            "the receiver pays no fee",
            [receivers[0].clone(), other.clone()],
            70_000,
            unpaid,
        ),
        ("the receiver pays more", [less, other], 70_000, unpaid),
        ("the slot pays more", honest.clone(), 70_100, amount),
        ("the fee stays in the treasury", honest, 69_100, amount),
    ];
    for (what, payouts, taken, reason) in cases {
        let tx = with_treasury(&chain, &[], &payouts, &next, before - taken);
        let block = block_with(&chain, &m, vec![tx], &mut pow);
        assert_rejected(&mut chain, &m, what, block, reason, &mut pow);
    }
    mine(&mut chain, &m, &mut pow); // h15
    assert_eq!(earned(&chain), 900);
    assert_eq!(state(&chain).slots, next.slots);
    for r in [&net, &receivers[1]] {
        let paid = chain.utxos_for_addresses(&[r.addr_hash]);
        assert_eq!(paid.len(), 1);
        assert_eq!(paid[0].1.output, *r);
    }
    let treasury = chain.get_utxo(&state(&chain).treasury.unwrap()).unwrap();
    assert_eq!(treasury.output.amount, before - 70_000);
    assert_unaffected(&chain, &mut pow);
}

#[test]
fn a_flood_of_deposits_does_not_stall_votes_or_the_treasury() {
    let mut pow = RandomXEngine::new();
    let m = miner();
    // More deposits than a tx can have inputs. They all pay the same address, so that the test
    // signs little: with different ones they would run out of bytes instead.
    const FLOOD: usize = MAX_TX_IO + 76;
    let flood = deposit(1, 0xd1);
    let deposits = |n: usize| vec![Output::new_v2(flood.address(), 5_000); n];
    let mut chain = bootstrapped(&m, deposits(FLOOD / 2), &mut pow); // h4
    let receiver = Output::new_v1([0xee; 32], 1_000);
    // The proposal is funded after the first half of the flood.
    let mut outputs = deposits(FLOOD / 2);
    outputs.push(Output::new_v2(
        proposal(0, &receiver).address(),
        PROPOSAL_BOND,
    ));
    // So is a deposit to another slot, which pays a fee.
    let paying = TaggedKey::Deposit {
        slot: 2,
        dest: [0xd2; DEST_LEN],
        fee: 500,
    }
    .output(None);
    outputs.push(Output::new_v2(paying.address(), 50_000));
    let tx = spend(&chain, &m, coinbase_op(2), outputs, 5_000);
    let block = block_with(&chain, &m, vec![tx], &mut pow);
    chain.add_block(block, &mut pow).unwrap(); // h5
    chain.drivechain_register(flood);
    chain.drivechain_register(proposal(0, &receiver));
    chain.drivechain_register(paying);
    assert_eq!(chain.drivechain_pending().unwrap().len(), FLOOD + 2);

    // The next block takes the voted proposal, the deposit with a fee and, of the others, as many
    // as fit, the oldest ones.
    set_vote(0, up(&receiver));
    mine(&mut chain, &m, &mut pow); // h6
    let st = state(&chain);
    assert_eq!(st.slots[0].candidates[0].votes, 1);
    assert_eq!(st.slots[2].balance, 49_500);
    let fit = MAX_TX_IO - 3; // besides the treasury, the proposal and the one with a fee
    assert_eq!(st.slots[1].balance, fit as u64 * 5_000);
    let left = chain.drivechain_pending().unwrap();
    assert_eq!(left.len(), FLOOD - fit);
    assert!(left.iter().all(|p| p.outpoint.height == 5));

    // The one after takes the rest, and still votes.
    mine(&mut chain, &m, &mut pow); // h7
    let st = state(&chain);
    assert_eq!(st.slots[0].candidates[0].votes, 2);
    assert_eq!(st.slots[1].balance, FLOOD as u64 * 5_000);
    assert!(chain.drivechain_pending().unwrap().is_empty());
}
