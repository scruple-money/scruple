use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use scruple::crypto::format_address_bech32m;
use scruple::params::Network;
use scruple::pool::{
    run_pool_miner_with_telemetry, PoolClientMsg, PoolLiveTelemetry, PoolMineConfig, PoolServerMsg,
    PROTOCOL_VERSION,
};
use tungstenite::Message;

fn devnet_address() -> String {
    format_address_bech32m(Network::Devnet, 1, &[1u8; 32])
}

fn soak() -> Duration {
    std::env::var("LINK_SOAK_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(Duration::from_secs(75), Duration::from_secs)
}

fn mining_threads() -> usize {
    std::env::var("LINK_MINING_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

fn welcome() -> Message {
    Message::Text(
        serde_json::to_string(&PoolServerMsg::Welcome {
            protocol: PROTOCOL_VERSION.into(),
            pool_name: "link test".into(),
            network: "devnet".into(),
            fee_bps: 0,
            maturity: 2,
            min_payout_grains: 1,
            worker_id: "w-link".into(),
            share_difficulty: 1,
        })
        .unwrap(),
    )
}

fn unmasked_text_frame(payload: &[u8]) -> Vec<u8> {
    assert!(payload.len() < 126);
    let mut frame = vec![0x81, payload.len() as u8];
    frame.extend_from_slice(payload);
    frame
}

fn accept_and_welcome(listener: &TcpListener) -> tungstenite::WebSocket<TcpStream> {
    let (tcp, _) = listener.accept().unwrap();
    let mut ws = tungstenite::accept(tcp).unwrap();
    match ws.read().unwrap() {
        Message::Text(t) => {
            let hello: PoolClientMsg = serde_json::from_str(&t).unwrap();
            assert!(matches!(hello, PoolClientMsg::Hello { .. }));
        }
        other => panic!("expected hello, got {other:?}"),
    }
    ws.send(welcome()).unwrap();
    ws
}

struct Miner {
    stop: Arc<AtomicBool>,
    telemetry: Arc<PoolLiveTelemetry>,
    handle: thread::JoinHandle<Result<scruple::pool::PoolMineStats, String>>,
}

impl Miner {
    fn start(config: PoolMineConfig) -> Miner {
        let stop = Arc::new(AtomicBool::new(false));
        let telemetry = Arc::new(PoolLiveTelemetry::new(config.pool_url.clone()));
        let (s, t) = (Arc::clone(&stop), Arc::clone(&telemetry));
        let handle = thread::spawn(move || run_pool_miner_with_telemetry(&config, s, t));
        Miner {
            stop,
            telemetry,
            handle,
        }
    }

    fn wait_connected(&self) {
        let started = Instant::now();
        while !self.telemetry.snapshot().connected {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "miner never connected"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn finish(self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = self.handle.join();
    }
}

#[test]
fn a_trickling_pool_link_slower_than_one_frame_per_limit_stays_connected() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("ws://{}/ws", listener.local_addr().unwrap());
    let miner = Miner::start(PoolMineConfig::new(
        url,
        devnet_address(),
        "trickle",
        mining_threads(),
        false,
    ));

    let mut ws = accept_and_welcome(&listener);
    miner.wait_connected();
    let pong = serde_json::to_vec(&PoolServerMsg::Pong {
        ts: 1,
        pool_hps: Some(1),
        workers: Some(1),
        pending_grains: Some(0),
    })
    .unwrap();
    let frame = unmasked_text_frame(&pong);
    let soak = soak();
    let gap = soak.mul_f64(1.2) / frame.len() as u32;
    let tcp = ws.get_mut();
    tcp.set_nodelay(true).unwrap();

    let started = Instant::now();
    let mut sent = 0usize;
    while started.elapsed() < soak {
        let _ = tcp.write_all(&frame[sent % frame.len()..][..1]);
        sent += 1;
        thread::sleep(gap);
        let snap = miner.telemetry.snapshot();
        assert!(
            snap.connected,
            "miner dropped a trickling link after {:?} with {sent} bytes trickled: {:?}",
            started.elapsed(),
            snap.last_error
        );
    }
    listener.set_nonblocking(true).unwrap();
    assert!(
        listener.accept().is_err(),
        "the miner reconnected during the soak"
    );
    miner.finish();
}

fn can_unshare() -> bool {
    std::process::Command::new("unshare")
        .args(["-rn", "true"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn assert_dead_pool_detected(cut_link: impl FnOnce(u16)) {
    let keepalive = Duration::from_millis(500);
    let missed = 2;
    let limit = keepalive * missed;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("ws://127.0.0.1:{port}/ws");
    let config = PoolMineConfig::new(url, devnet_address(), "dead", 1, false)
        .with_keepalive(keepalive, missed)
        .unwrap();
    let miner = Miner::start(config);
    let ws = accept_and_welcome(&listener);
    miner.wait_connected();

    cut_link(port);
    let dropped_at = Instant::now();

    let why = loop {
        let snap = miner.telemetry.snapshot();
        if !snap.connected {
            break snap.last_error.unwrap_or_default();
        }
        assert!(
            dropped_at.elapsed() < limit + Duration::from_secs(2),
            "dead pool still connected after {:?}",
            dropped_at.elapsed()
        );
        thread::sleep(Duration::from_millis(20));
    };
    let took = dropped_at.elapsed();
    assert!(why.contains("timed out (idle)"), "{why}");
    assert!(why.contains("no bytes moved"), "{why}");
    assert!(
        took >= limit - Duration::from_millis(100),
        "dropped too early: {took:?}"
    );
    drop(ws);
    miner.finish();
}

#[test]
fn a_silent_pool_holding_the_connection_open_is_detected_within_the_derived_limit() {
    assert_dead_pool_detected(|_| {});
}

#[test]
fn a_pool_whose_packets_are_dropped_is_detected_within_the_derived_limit() {
    if std::env::var_os("LINK_NETNS").is_none() {
        if !can_unshare() {
            println!(
                "skipped a_pool_whose_packets_are_dropped_is_detected_within_the_derived_limit: unshare -rn true failed on this host"
            );
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new("unshare")
            .arg("-rn")
            .arg(exe)
            .args([
                "--exact",
                "a_pool_whose_packets_are_dropped_is_detected_within_the_derived_limit",
                "--nocapture",
            ])
            .env("LINK_NETNS", "1")
            .output()
            .expect("unshare -rn is needed to drop packets in a private network namespace");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "{text}");
        assert!(text.contains("1 passed"), "{text}");
        return;
    }
    let sh = |cmd: &str| {
        let ok = std::process::Command::new("sh")
            .args(["-c", cmd])
            .env("PATH", "/usr/sbin:/sbin:/usr/bin:/bin")
            .status()
            .unwrap()
            .success();
        assert!(ok, "{cmd}");
    };
    sh("ip link set lo up");
    assert_dead_pool_detected(|port| {
        sh("nft add table inet linkdrop");
        sh("nft add chain inet linkdrop out '{ type filter hook output priority 0; }'");
        sh(&format!(
            "nft add rule inet linkdrop out tcp sport {port} drop"
        ));
        sh(&format!(
            "nft add rule inet linkdrop out tcp dport {port} drop"
        ));
    });
}
