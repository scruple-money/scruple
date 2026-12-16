use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub struct LinkCounters {
    read: AtomicU64,
    written: AtomicU64,
}

impl LinkCounters {
    pub fn bytes_read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }

    pub fn bytes_written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
pub struct CountedTcp {
    inner: TcpStream,
    link: Arc<LinkCounters>,
}

impl CountedTcp {
    pub fn new(inner: TcpStream) -> Self {
        Self {
            inner,
            link: Arc::new(LinkCounters::default()),
        }
    }

    pub fn tcp(&self) -> &TcpStream {
        &self.inner
    }

    pub fn link(&self) -> Arc<LinkCounters> {
        Arc::clone(&self.link)
    }
}

impl Read for CountedTcp {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.link.read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

impl Write for CountedTcp {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.link.written.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelTcp {
    pub bytes_received: u64,
    pub bytes_acked: Option<u64>,
    pub rtt: Duration,
}

#[cfg(target_os = "linux")]
pub fn kernel_tcp(tcp: &TcpStream, _written: u64) -> Option<KernelTcp> {
    use std::os::fd::AsRawFd;
    let mut info: libc::tcp_info = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::tcp_info>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            tcp.as_raw_fd(),
            libc::IPPROTO_TCP,
            libc::TCP_INFO,
            (&mut info as *mut libc::tcp_info).cast(),
            &mut len,
        )
    };
    let needed = std::mem::offset_of!(libc::tcp_info, tcpi_bytes_received) + 8;
    if rc != 0 || (len as usize) < needed {
        return None;
    }
    Some(KernelTcp {
        bytes_received: info.tcpi_bytes_received,
        bytes_acked: Some(info.tcpi_bytes_acked),
        rtt: Duration::from_micros(u64::from(info.tcpi_rtt) + 4 * u64::from(info.tcpi_rttvar)),
    })
}

#[cfg(target_os = "macos")]
pub fn kernel_tcp(tcp: &TcpStream, written: u64) -> Option<KernelTcp> {
    use std::os::fd::AsRawFd;
    let mut info: libc::tcp_connection_info = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::tcp_connection_info>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            tcp.as_raw_fd(),
            libc::IPPROTO_TCP,
            libc::TCP_CONNECTION_INFO,
            (&mut info as *mut libc::tcp_connection_info).cast(),
            &mut len,
        )
    };
    if rc != 0 || (len as usize) < std::mem::size_of::<libc::tcp_connection_info>() {
        return None;
    }
    Some(KernelTcp {
        bytes_received: info.tcpi_rxbytes,
        bytes_acked: Some(written.saturating_sub(u64::from(info.tcpi_snd_sbbytes))),
        rtt: Duration::from_millis(u64::from(info.tcpi_srtt) + 4 * u64::from(info.tcpi_rttvar)),
    })
}

#[cfg(windows)]
pub fn kernel_tcp(tcp: &TcpStream, _written: u64) -> Option<KernelTcp> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{TCP_INFO_v0, WSAIoctl, SIO_TCP_INFO};
    let version: u32 = 0;
    let mut info: TCP_INFO_v0 = unsafe { std::mem::zeroed() };
    let mut returned: u32 = 0;
    let rc = unsafe {
        WSAIoctl(
            tcp.as_raw_socket() as usize,
            SIO_TCP_INFO,
            (&version as *const u32).cast(),
            std::mem::size_of::<u32>() as u32,
            (&mut info as *mut TCP_INFO_v0).cast(),
            std::mem::size_of::<TCP_INFO_v0>() as u32,
            &mut returned,
            std::ptr::null_mut(),
            None,
        )
    };
    if rc != 0 || (returned as usize) < std::mem::size_of::<TCP_INFO_v0>() {
        return None;
    }
    Some(KernelTcp {
        bytes_received: info.BytesIn,
        bytes_acked: None,
        rtt: Duration::from_micros(u64::from(info.RttUs)),
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub fn kernel_tcp(_tcp: &TcpStream, _written: u64) -> Option<KernelTcp> {
    None
}

pub fn idle_limit(cadence: Duration, missed_keepalives: u32, round_trip: Duration) -> Duration {
    cadence
        .saturating_mul(missed_keepalives)
        .saturating_add(round_trip)
}

#[derive(Debug, Clone, Copy, Default)]
struct HighWater {
    app_read: u64,
    kernel_received: u64,
    kernel_acked: u64,
}

impl HighWater {
    fn raise(&mut self, app_read: u64, kernel: Option<KernelTcp>) -> bool {
        let mut moved = false;
        let mut bump = |seen: &mut u64, now: u64| {
            if now > *seen {
                *seen = now;
                moved = true;
            }
        };
        bump(&mut self.app_read, app_read);
        if let Some(k) = kernel {
            bump(&mut self.kernel_received, k.bytes_received);
            if let Some(acked) = k.bytes_acked {
                bump(&mut self.kernel_acked, acked);
            }
        }
        moved
    }
}

#[derive(Debug)]
pub struct LinkWatch {
    link: Arc<LinkCounters>,
    keepalive: Duration,
    missed_keepalives: u32,
    seen: HighWater,
    last_moved_at: Instant,
    kernel_rtt: Duration,
    app_rtt: Duration,
    peer_ping_gap: Duration,
}

impl LinkWatch {
    pub fn new(link: Arc<LinkCounters>, keepalive: Duration, missed_keepalives: u32) -> Self {
        Self {
            link,
            keepalive,
            missed_keepalives,
            seen: HighWater::default(),
            last_moved_at: Instant::now(),
            kernel_rtt: Duration::ZERO,
            app_rtt: Duration::ZERO,
            peer_ping_gap: Duration::ZERO,
        }
    }

    pub fn observe(&mut self, tcp: Option<&TcpStream>) {
        let kernel = tcp.and_then(|t| kernel_tcp(t, self.link.bytes_written()));
        if let Some(k) = kernel {
            self.kernel_rtt = k.rtt;
        }
        if self.seen.raise(self.link.bytes_read(), kernel) {
            self.last_moved_at = Instant::now();
        }
    }

    pub fn app_round_trip(&mut self, rtt: Duration) {
        self.app_rtt = rtt;
    }

    pub fn peer_ping_gap(&mut self, gap: Duration) {
        self.peer_ping_gap = gap;
    }

    pub fn cadence(&self) -> Duration {
        self.keepalive.max(self.peer_ping_gap)
    }

    pub fn round_trip(&self) -> Duration {
        self.kernel_rtt.max(self.app_rtt)
    }

    pub fn limit(&self) -> Duration {
        idle_limit(self.cadence(), self.missed_keepalives, self.round_trip())
    }

    pub fn since_last_byte(&self) -> Duration {
        self.last_moved_at.elapsed()
    }

    pub fn is_idle(&self) -> bool {
        self.since_last_byte() > self.limit()
    }

    pub fn summary(&self) -> String {
        format!(
            "in {} B, out {} B, last byte {:.1}s ago, limit {:.1}s",
            self.link.bytes_read(),
            self.link.bytes_written(),
            self.since_last_byte().as_secs_f64(),
            self.limit().as_secs_f64(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn pair() -> (CountedTcp, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        (CountedTcp::new(client), server)
    }

    pub const IDLE_LIMIT_VECTORS: [(u64, u32, u64, u64); 7] = [
        (15_000, 6, 0, 90_000),
        (15_000, 3, 0, 45_000),
        (15_000, 4, 250, 60_250),
        (2_000, 1, 0, 2_000),
        (60_000, 2, 1_500, 121_500),
        (500, 10, 40, 5_040),
        (1, 0, 7, 7),
    ];

    #[test]
    fn limit_is_whole_missed_keepalives_plus_round_trip() {
        for (cadence_ms, missed, rtt_ms, expected_ms) in IDLE_LIMIT_VECTORS {
            assert_eq!(
                idle_limit(
                    Duration::from_millis(cadence_ms),
                    missed,
                    Duration::from_millis(rtt_ms)
                ),
                Duration::from_millis(expected_ms),
                "cadence {cadence_ms} ms, missed {missed}, rtt {rtt_ms} ms"
            );
        }
    }

    #[test]
    fn counted_tcp_counts_bytes_both_ways() {
        let (mut ours, mut theirs) = pair();
        ours.write_all(b"hello").unwrap();
        theirs.write_all(b"abc").unwrap();
        let mut buf = [0u8; 3];
        ours.read_exact(&mut buf).unwrap();
        assert_eq!(ours.link().bytes_written(), 5);
        assert_eq!(ours.link().bytes_read(), 3);
    }

    #[test]
    fn bytes_waiting_unread_in_the_kernel_count_as_moved() {
        let (ours, mut theirs) = pair();
        let mut watch = LinkWatch::new(ours.link(), Duration::from_secs(1), 1);
        watch.observe(Some(ours.tcp()));
        let before = watch.last_moved_at;
        std::thread::sleep(Duration::from_millis(20));
        theirs.write_all(b"x").unwrap();
        std::thread::sleep(Duration::from_millis(20));
        watch.observe(Some(ours.tcp()));
        assert_eq!(ours.link().bytes_read(), 0);
        if kernel_tcp(ours.tcp(), 0).is_some() {
            assert!(watch.last_moved_at > before);
        }
    }

    #[test]
    fn acked_sends_count_as_moved_where_the_kernel_reports_them() {
        let (mut ours, _theirs) = pair();
        let mut watch = LinkWatch::new(ours.link(), Duration::from_secs(1), 1);
        watch.observe(Some(ours.tcp()));
        watch.last_moved_at = Instant::now() - Duration::from_secs(5);
        ours.write_all(b"ping").unwrap();
        std::thread::sleep(Duration::from_millis(50));
        watch.observe(Some(ours.tcp()));
        let reports_acks = kernel_tcp(ours.tcp(), ours.link().bytes_written())
            .is_some_and(|k| k.bytes_acked.is_some());
        assert_eq!(
            watch.since_last_byte() < Duration::from_secs(1),
            reports_acks
        );
    }

    #[test]
    fn unacked_writes_alone_do_not_count_as_moved() {
        let (ours, _theirs) = pair();
        let link = ours.link();
        let mut watch = LinkWatch::new(Arc::clone(&link), Duration::from_secs(1), 1);
        watch.observe(Some(ours.tcp()));
        watch.last_moved_at = Instant::now() - Duration::from_secs(5);
        link.written.fetch_add(1000, Ordering::Relaxed);
        watch.observe(None);
        assert!(watch.since_last_byte() >= Duration::from_secs(5));
    }

    #[test]
    fn a_counter_going_backwards_is_not_movement() {
        let mut seen = HighWater::default();
        let k = |r| {
            Some(KernelTcp {
                bytes_received: r,
                bytes_acked: None,
                rtt: Duration::ZERO,
            })
        };
        assert!(seen.raise(10, k(100)));
        assert!(!seen.raise(10, k(90)));
        assert!(!seen.raise(10, k(100)));
        assert!(seen.raise(10, k(101)));
    }

    #[test]
    fn idle_after_the_limit_and_a_slower_peer_cadence_widens_it() {
        let (ours, _theirs) = pair();
        let mut watch = LinkWatch::new(ours.link(), Duration::from_secs(5), 4);
        assert_eq!(watch.limit(), Duration::from_secs(20));
        watch.peer_ping_gap(Duration::from_secs(15));
        watch.app_round_trip(Duration::from_secs(2));
        assert_eq!(watch.limit(), Duration::from_secs(62));
        assert!(!watch.is_idle());
        watch.last_moved_at = Instant::now() - Duration::from_secs(63);
        assert!(watch.is_idle());
        assert!(
            watch.summary().contains("limit 62.0s"),
            "{}",
            watch.summary()
        );
    }
}
