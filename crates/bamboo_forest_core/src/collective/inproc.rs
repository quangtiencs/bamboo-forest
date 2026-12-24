//! Workers as threads of one process (tests, and shards of one machine).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::{Communicator, ReduceOp, comm_error};
use crate::error::Result;

#[derive(Debug)]
enum Payload {
    Floats(Vec<f64>),
    Bytes(Vec<u8>),
}

/// One collective round of a lane: inputs fill in, then every worker reads
/// the full set before the next round may start.
#[derive(Debug, Default)]
struct Round {
    inputs: Vec<Option<Payload>>,
    arrived: usize,
    output: Option<Arc<Vec<Payload>>>,
    remaining: usize,
}

#[derive(Debug)]
struct Slot {
    round: Mutex<Round>,
    cv: Condvar,
}

#[derive(Debug)]
struct Shared {
    world: usize,
    slots: Vec<Slot>,
    aborted: AtomicBool,
}

/// A worker of an in-process group (see [`InProc::group`]).
#[derive(Debug, Clone)]
pub struct InProc {
    rank: usize,
    shared: Arc<Shared>,
}

impl InProc {
    /// `world` connected workers with `lanes` lanes each, one per thread.
    pub fn group(world: usize, lanes: usize) -> Vec<InProc> {
        let world = world.max(1);
        let shared = Arc::new(Shared {
            world,
            slots: (0..lanes.max(1))
                .map(|_| Slot {
                    round: Mutex::new(Round {
                        inputs: (0..world).map(|_| None).collect(),
                        ..Round::default()
                    }),
                    cv: Condvar::new(),
                })
                .collect(),
            aborted: AtomicBool::new(false),
        });
        (0..world)
            .map(|rank| InProc {
                rank,
                shared: shared.clone(),
            })
            .collect()
    }

    fn wait<'a>(
        &self,
        slot: &'a Slot,
        guard: MutexGuard<'a, Round>,
    ) -> Result<MutexGuard<'a, Round>> {
        if self.shared.aborted.load(Ordering::SeqCst) {
            return Err(comm_error("a worker aborted the fit"));
        }
        let g = slot.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        if self.shared.aborted.load(Ordering::SeqCst) {
            return Err(comm_error("a worker aborted the fit"));
        }
        Ok(g)
    }

    /// Deposit `payload`, wait for every worker's, return all of them.
    fn exchange(&self, lane: usize, payload: Payload) -> Result<Arc<Vec<Payload>>> {
        let slot = self
            .shared
            .slots
            .get(lane)
            .ok_or_else(|| comm_error(format!("no lane {lane}")))?;
        let mut r = slot.round.lock().unwrap_or_else(|p| p.into_inner());
        // The previous round is still being read.
        while r.output.is_some() {
            r = self.wait(slot, r)?;
        }
        r.inputs[self.rank] = Some(payload);
        r.arrived += 1;
        if r.arrived == self.shared.world {
            let all = r
                .inputs
                .iter_mut()
                .map(|p| p.take().expect("every worker deposited"))
                .collect();
            r.output = Some(Arc::new(all));
            r.arrived = 0;
            r.remaining = self.shared.world;
            slot.cv.notify_all();
        } else {
            while r.output.is_none() {
                r = self.wait(slot, r)?;
            }
        }
        let out = r.output.clone().expect("output is set");
        r.remaining -= 1;
        if r.remaining == 0 {
            r.output = None;
            slot.cv.notify_all();
        }
        Ok(out)
    }
}

impl Communicator for InProc {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.shared.world
    }

    fn lanes(&self) -> usize {
        self.shared.slots.len()
    }

    fn allreduce(&self, lane: usize, buf: &mut [f64], op: ReduceOp) -> Result<()> {
        let all = self.exchange(lane, Payload::Floats(buf.to_vec()))?;
        // Rank order, identical on every worker.
        for (i, p) in all.iter().enumerate() {
            let Payload::Floats(v) = p else {
                return Err(comm_error("workers disagree on the operation"));
            };
            if v.len() != buf.len() {
                return Err(comm_error("workers disagree on the buffer length"));
            }
            if i == 0 {
                buf.copy_from_slice(v);
            } else {
                op.apply(buf, v);
            }
        }
        Ok(())
    }

    fn allgather(&self, lane: usize, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let all = self.exchange(lane, Payload::Bytes(data.to_vec()))?;
        all.iter()
            .map(|p| match p {
                Payload::Bytes(b) => Ok(b.clone()),
                Payload::Floats(_) => Err(comm_error("workers disagree on the operation")),
            })
            .collect()
    }

    fn abort(&self) {
        self.shared.aborted.store(true, Ordering::SeqCst);
        for slot in &self.shared.slots {
            let _guard = slot.round.lock().unwrap_or_else(|p| p.into_inner());
            slot.cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sum, a minimum and a gather, as one worker saw them.
    type Outcome = (Vec<f64>, Vec<f64>, Vec<Vec<u8>>);

    #[test]
    fn reductions_and_gathers_agree_on_every_worker() {
        let group = InProc::group(3, 2);
        let out: Vec<Outcome> = std::thread::scope(|s| {
            let handles: Vec<_> = group
                .iter()
                .map(|c| {
                    s.spawn(move || {
                        let r = c.rank() as f64;
                        let mut a = vec![r, 1.0, -r];
                        c.allreduce(0, &mut a, ReduceOp::Sum).unwrap();
                        let mut b = vec![r, -r];
                        c.allreduce(1, &mut b, ReduceOp::Min).unwrap();
                        let g = c.allgather(0, &[c.rank() as u8; 2]).unwrap();
                        (a, b, g)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (a, b, g) in out {
            assert_eq!(a, vec![3.0, 3.0, -3.0]);
            assert_eq!(b, vec![0.0, -2.0]);
            assert_eq!(g, vec![vec![0, 0], vec![1, 1], vec![2, 2]]);
        }
    }

    #[test]
    fn abort_releases_waiting_workers() {
        let group = InProc::group(2, 1);
        let (a, b) = (group[0].clone(), group[1].clone());
        let waiter = std::thread::spawn(move || a.allreduce(0, &mut [1.0], ReduceOp::Sum));
        std::thread::sleep(std::time::Duration::from_millis(20));
        b.abort();
        assert!(waiter.join().unwrap().is_err());
    }
}
