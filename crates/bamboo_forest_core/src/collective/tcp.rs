//! Workers connected by TCP (std only): one ring per lane.
//!
//! Every worker binds a [`Listener`] first, the framework exchanges their
//! addresses, then [`Tcp::connect`] opens, for each lane, a connection to the
//! next worker and accepts one from the previous. Allreduce is the
//! bandwidth-optimal ring (reduce-scatter then allgather, `2 (W - 1)` steps of
//! `1 / W` of the buffer): each chunk is reduced in an order fixed by the number
//! of workers and then copied, so every worker gets bit-identical results.
//! Messages are written by one thread per lane, so a step's send and receive
//! overlap and large buffers cannot deadlock on full socket buffers.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::{Communicator, ReduceOp, comm_error};
use crate::error::Result;

const MAGIC: u32 = 0x4246_4331; // "BFC1"
/// Largest message accepted from a peer (bytes): guards against garbage.
const MAX_MESSAGE: u64 = 1 << 40;

/// A bound socket waiting for the other workers (see the module docs).
#[derive(Debug)]
pub struct Listener {
    inner: TcpListener,
    address: String,
}

impl Listener {
    /// Bind `bind` (`"host:port"`, port `0` for any free one) and advertise
    /// `advertise_host` with the bound port to the other workers.
    pub fn bind(bind: &str, advertise_host: &str) -> Result<Self> {
        let inner = TcpListener::bind(bind).map_err(|e| comm_error(format!("bind {bind}: {e}")))?;
        let port = inner
            .local_addr()
            .map_err(|e| comm_error(format!("bind {bind}: {e}")))?
            .port();
        let address = if advertise_host.contains(':') && !advertise_host.starts_with('[') {
            format!("[{advertise_host}]:{port}") // IPv6 literal
        } else {
            format!("{advertise_host}:{port}")
        };
        Ok(Self { inner, address })
    }

    /// The `"host:port"` other workers connect to.
    pub fn address(&self) -> &str {
        &self.address
    }
}

/// Connection settings shared by every worker of a fit.
#[derive(Debug, Clone, Copy)]
pub struct TcpOptions {
    /// Independent rings (concurrent trees).
    pub lanes: usize,
    /// Longest wait for a connection or a message from a peer.
    pub timeout: Duration,
    /// Identifies the fit: connections carrying another value are refused.
    pub session: u64,
}

/// One lane: the connection from the previous worker and the writer thread of
/// the connection to the next one.
#[derive(Debug)]
struct Ring {
    prev: TcpStream,
    next: Option<Sender<Vec<u8>>>,
    writer: Option<JoinHandle<()>>,
    writer_error: Arc<Mutex<Option<String>>>,
    prev_rank: usize,
}

impl Ring {
    fn send(&self, msg: Vec<u8>) -> Result<()> {
        if let Some(e) = self
            .writer_error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            return Err(comm_error(format!("sending to the next worker: {e}")));
        }
        self.next
            .as_ref()
            .expect("sender lives as long as the ring")
            .send(msg)
            .map_err(|_| comm_error("the writer to the next worker stopped"))
    }

    fn send_floats(&self, v: &[f64]) -> Result<()> {
        let mut msg = Vec::with_capacity(8 + 8 * v.len());
        msg.extend_from_slice(&(8 * v.len() as u64).to_le_bytes());
        for x in v {
            msg.extend_from_slice(&x.to_le_bytes());
        }
        self.send(msg)
    }

    fn send_bytes(&self, v: &[u8]) -> Result<()> {
        let mut msg = Vec::with_capacity(8 + v.len());
        msg.extend_from_slice(&(v.len() as u64).to_le_bytes());
        msg.extend_from_slice(v);
        self.send(msg)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.prev.read_exact(buf).map_err(|e| {
            let what = match e.kind() {
                ErrorKind::WouldBlock | ErrorKind::TimedOut => "timed out".to_string(),
                ErrorKind::UnexpectedEof => "connection closed".to_string(),
                _ => e.to_string(),
            };
            comm_error(format!("receiving from worker {}: {what}", self.prev_rank))
        })
    }

    fn recv_len(&mut self) -> Result<u64> {
        let mut h = [0u8; 8];
        self.read_exact(&mut h)?;
        let len = u64::from_le_bytes(h);
        if len > MAX_MESSAGE {
            return Err(comm_error(format!(
                "worker {} sent {len} bytes",
                self.prev_rank
            )));
        }
        Ok(len)
    }

    /// Receive `out.len()` floats: combined into `out` with `op`, or copied.
    fn recv_floats(&mut self, out: &mut [f64], op: Option<ReduceOp>) -> Result<()> {
        let len = self.recv_len()?;
        if len != 8 * out.len() as u64 {
            return Err(comm_error("workers disagree on the buffer length"));
        }
        let mut bytes = vec![0u8; len as usize];
        self.read_exact(&mut bytes)?;
        let values = bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8-byte chunk")));
        match op {
            None => out.iter_mut().zip(values).for_each(|(o, v)| *o = v),
            Some(ReduceOp::Sum) => out.iter_mut().zip(values).for_each(|(o, v)| *o += v),
            Some(ReduceOp::Min) => out.iter_mut().zip(values).for_each(|(o, v)| *o = o.min(v)),
        }
        Ok(())
    }

    fn recv_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.recv_len()?;
        let mut bytes = vec![0u8; len as usize];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // Closing the channel ends the writer once its queue is written.
        self.next = None;
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

/// A worker connected to the others by TCP (see the module docs).
#[derive(Debug)]
pub struct Tcp {
    rank: usize,
    world: usize,
    rings: Vec<Mutex<Ring>>,
    /// Every socket, to shut them down on abort.
    sockets: Vec<TcpStream>,
    aborted: AtomicBool,
}

fn handshake(session: u64, world: usize, rank: usize, lane: usize) -> [u8; 24] {
    let mut h = [0u8; 24];
    h[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    h[4..12].copy_from_slice(&session.to_le_bytes());
    h[12..16].copy_from_slice(&(world as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(rank as u32).to_le_bytes());
    h[20..24].copy_from_slice(&(lane as u32).to_le_bytes());
    h
}

fn connect_retry(address: &str, deadline: Instant) -> Result<TcpStream> {
    let mut last = String::from("no address");
    loop {
        let addrs: Vec<_> = match address.to_socket_addrs() {
            Ok(a) => a.collect(),
            Err(e) => {
                last = e.to_string();
                Vec::new()
            }
        };
        for a in &addrs {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(a, left.min(Duration::from_secs(10))) {
                Ok(s) => return Ok(s),
                Err(e) => last = e.to_string(),
            }
        }
        if Instant::now() >= deadline {
            return Err(comm_error(format!("connecting to {address}: {last}")));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

impl Tcp {
    /// Connect this worker (`rank`) to the others: `peers[i]` is the
    /// [`Listener::address`] of worker `i`, the same list on every worker.
    pub fn connect(
        listener: Listener,
        rank: usize,
        peers: &[String],
        opts: &TcpOptions,
    ) -> Result<Self> {
        let world = peers.len();
        if rank >= world {
            return Err(comm_error(format!("rank {rank} out of {world} workers")));
        }
        let lanes = opts.lanes.max(1);
        if world == 1 {
            return Ok(Self {
                rank,
                world,
                rings: Vec::new(),
                sockets: Vec::new(),
                aborted: AtomicBool::new(false),
            });
        }
        let deadline = Instant::now() + opts.timeout;
        let (next, prev) = ((rank + 1) % world, (rank + world - 1) % world);
        let mut outgoing = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let mut s = connect_retry(&peers[next], deadline)?;
            s.set_nodelay(true).map_err(comm_error)?;
            s.write_all(&handshake(opts.session, world, rank, lane))
                .map_err(|e| comm_error(format!("connecting to worker {next}: {e}")))?;
            outgoing.push(s);
        }
        let mut incoming: Vec<Option<TcpStream>> = (0..lanes).map(|_| None).collect();
        listener.inner.set_nonblocking(true).map_err(comm_error)?;
        while incoming.iter().any(Option::is_none) {
            match listener.inner.accept() {
                Ok((mut s, _)) => {
                    s.set_nonblocking(false).map_err(comm_error)?;
                    s.set_read_timeout(Some(Duration::from_secs(10)))
                        .map_err(comm_error)?;
                    let mut h = [0u8; 24];
                    if s.read_exact(&mut h).is_err() {
                        continue;
                    }
                    let word =
                        |a: usize| u32::from_le_bytes(h[a..a + 4].try_into().expect("4 bytes"));
                    let session = u64::from_le_bytes(h[4..12].try_into().expect("8 bytes"));
                    let (from, lane) = (word(16) as usize, word(20) as usize);
                    // Strangers and duplicates are dropped, not fatal.
                    if word(0) == MAGIC
                        && session == opts.session
                        && word(12) as usize == world
                        && from == prev
                        && lane < lanes
                        && incoming[lane].is_none()
                    {
                        s.set_nodelay(true).map_err(comm_error)?;
                        incoming[lane] = Some(s);
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err(comm_error(format!(
                            "timed out waiting for worker {prev} to connect"
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => return Err(comm_error(format!("accepting connections: {e}"))),
            }
        }
        let mut sockets = Vec::with_capacity(2 * lanes);
        let mut rings = Vec::with_capacity(lanes);
        for (out, inc) in outgoing.into_iter().zip(incoming) {
            let inc = inc.expect("every lane is connected");
            inc.set_read_timeout(Some(opts.timeout))
                .map_err(comm_error)?;
            out.set_write_timeout(Some(opts.timeout))
                .map_err(comm_error)?;
            sockets.push(inc.try_clone().map_err(comm_error)?);
            sockets.push(out.try_clone().map_err(comm_error)?);
            let (tx, rx) = channel::<Vec<u8>>();
            let writer_error = Arc::new(Mutex::new(None));
            let err_slot = writer_error.clone();
            let mut out = out;
            let writer = std::thread::Builder::new()
                .name("bamboo_forest-ring-writer".into())
                .spawn(move || {
                    while let Ok(msg) = rx.recv() {
                        if let Err(e) = out.write_all(&msg) {
                            *err_slot.lock().unwrap_or_else(|p| p.into_inner()) =
                                Some(e.to_string());
                            let _ = out.shutdown(Shutdown::Both);
                            break;
                        }
                    }
                })
                .map_err(comm_error)?;
            rings.push(Mutex::new(Ring {
                prev: inc,
                next: Some(tx),
                writer: Some(writer),
                writer_error,
                prev_rank: prev,
            }));
        }
        Ok(Self {
            rank,
            world,
            rings,
            sockets,
            aborted: AtomicBool::new(false),
        })
    }

    fn ring(&self, lane: usize) -> Result<std::sync::MutexGuard<'_, Ring>> {
        if self.aborted.load(Ordering::SeqCst) {
            return Err(comm_error("the fit was aborted"));
        }
        let ring = self
            .rings
            .get(lane)
            .ok_or_else(|| comm_error(format!("no lane {lane}")))?;
        Ok(ring.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

impl Communicator for Tcp {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world
    }

    fn lanes(&self) -> usize {
        self.rings.len().max(1)
    }

    fn allreduce(&self, lane: usize, buf: &mut [f64], op: ReduceOp) -> Result<()> {
        let w = self.world;
        if w == 1 {
            return Ok(());
        }
        let mut ring = self.ring(lane)?;
        let (n, r) = (buf.len(), self.rank);
        let range = |c: usize| (c * n / w)..((c + 1) * n / w);
        // Reduce-scatter: after it, this worker holds the reduced chunk r + 1.
        for s in 0..w - 1 {
            ring.send_floats(&buf[range((r + w - s) % w)])?;
            ring.recv_floats(&mut buf[range((r + 2 * w - s - 1) % w)], Some(op))?;
        }
        // Allgather of the reduced chunks.
        for s in 0..w - 1 {
            ring.send_floats(&buf[range((r + 1 + w - s) % w)])?;
            ring.recv_floats(&mut buf[range((r + w - s) % w)], None)?;
        }
        Ok(())
    }

    fn allgather(&self, lane: usize, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let w = self.world;
        if w == 1 {
            return Ok(vec![data.to_vec()]);
        }
        let mut ring = self.ring(lane)?;
        let r = self.rank;
        let mut items: Vec<Option<Vec<u8>>> = (0..w).map(|_| None).collect();
        items[r] = Some(data.to_vec());
        for s in 0..w - 1 {
            ring.send_bytes(
                items[(r + w - s) % w]
                    .as_deref()
                    .expect("received last step"),
            )?;
            items[(r + 2 * w - s - 1) % w] = Some(ring.recv_bytes()?);
        }
        Ok(items
            .into_iter()
            .map(|i| i.expect("every item arrived"))
            .collect())
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        for s in &self.sockets {
            let _ = s.shutdown(Shutdown::Both);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sum, a minimum and a gather, as one worker saw them.
    type Outcome = (Vec<f64>, Vec<f64>, Vec<Vec<u8>>);

    fn cluster(world: usize, lanes: usize) -> Vec<Tcp> {
        let listeners: Vec<Listener> = (0..world)
            .map(|_| Listener::bind("127.0.0.1:0", "127.0.0.1").unwrap())
            .collect();
        let peers: Vec<String> = listeners.iter().map(|l| l.address().to_string()).collect();
        let opts = TcpOptions {
            lanes,
            timeout: Duration::from_secs(20),
            session: 42,
        };
        std::thread::scope(|s| {
            let hs: Vec<_> = listeners
                .into_iter()
                .enumerate()
                .map(|(r, l)| {
                    let peers = &peers;
                    s.spawn(move || Tcp::connect(l, r, peers, &opts).unwrap())
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    #[test]
    fn ring_allreduce_is_identical_on_every_worker() {
        for world in [1, 2, 3, 5] {
            let comms = cluster(world, 2);
            let results: Vec<Outcome> = std::thread::scope(|s| {
                let hs: Vec<_> = comms
                    .iter()
                    .map(|c| {
                        s.spawn(move || {
                            let r = c.rank() as f64;
                            // Longer and shorter than the number of workers.
                            let mut a: Vec<f64> = (0..1000).map(|i| (i as f64) * 0.1 + r).collect();
                            c.allreduce(0, &mut a, ReduceOp::Sum).unwrap();
                            let mut b = vec![-r, r];
                            c.allreduce(1, &mut b, ReduceOp::Min).unwrap();
                            let g = c.allgather(0, &vec![c.rank() as u8; c.rank()]).unwrap();
                            (a, b, g)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let w = world as f64;
            let base = &results[0];
            for (a, b, g) in &results {
                assert_eq!(a, &base.0, "bit-identical results");
                for (i, v) in a.iter().enumerate() {
                    let want = w * (i as f64) * 0.1 + w * (w - 1.0) / 2.0;
                    assert!((v - want).abs() < 1e-9);
                }
                assert_eq!(b, &vec![-(w - 1.0), 0.0]);
                let want: Vec<Vec<u8>> = (0..world).map(|r| vec![r as u8; r]).collect();
                assert_eq!(g, &want);
            }
        }
    }

    #[test]
    fn a_closed_peer_fails_instead_of_hanging() {
        let mut comms = cluster(2, 1);
        let survivor = comms.remove(0);
        drop(comms); // worker 1 goes away
        let mut buf = vec![1.0; 4];
        assert!(survivor.allreduce(0, &mut buf, ReduceOp::Sum).is_err());
    }

    #[test]
    fn strangers_are_refused() {
        let l = Listener::bind("127.0.0.1:0", "127.0.0.1").unwrap();
        let addr = l.address().to_string();
        let opts = TcpOptions {
            lanes: 1,
            timeout: Duration::from_millis(500),
            session: 7,
        };
        // Worker 1 never shows up; a stranger connects with a wrong session.
        let stranger = std::thread::spawn(move || {
            let mut s = connect_retry(&addr, Instant::now() + Duration::from_secs(5)).unwrap();
            s.write_all(&handshake(8, 2, 1, 0)).unwrap();
            s
        });
        let other = Listener::bind("127.0.0.1:0", "127.0.0.1").unwrap();
        let peers = vec![l.address().to_string(), other.address().to_string()];
        let err = Tcp::connect(l, 0, &peers, &opts).unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
        drop(stranger.join());
    }
}
