//! Minimal std-only parallel helpers.
//!
//! Results never depend on the number of threads: work items are processed
//! independently and collected in index order.

/// Number of worker threads to use for a requested `n_jobs`
/// (`0` or negative = all available cores, like scikit-learn's `-1`).
pub fn resolve_threads(n_jobs: i32) -> usize {
    if cfg!(target_arch = "wasm32") {
        return 1;
    }
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    if n_jobs <= 0 {
        available
    } else {
        (n_jobs as usize).min(available.max(1))
    }
}

/// Map `f` over `0..n` using up to `threads` threads; output is in index order.
pub fn map_indexed<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if threads <= 1 || n <= 1 || cfg!(target_arch = "wasm32") {
        return (0..n).map(f).collect();
    }
    let threads = threads.min(n);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let results = std::sync::Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    local.push((i, f(i)));
                }
                results.lock().expect("worker panicked").extend(local);
            });
        }
    });
    for (i, v) in results.into_inner().expect("worker panicked") {
        slots[i] = Some(v);
    }
    slots
        .into_iter()
        .map(|v| v.expect("every index is produced"))
        .collect()
}

/// Run `f(chunk_index, chunk)` on disjoint mutable chunks of `data` of size `chunk`
/// in parallel. The first element of chunk `i` is `data[i * chunk]`.
pub fn for_each_chunk_mut<T, F>(data: &mut [T], chunk: usize, threads: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let chunk = chunk.max(1);
    if threads <= 1 || data.len() <= chunk || cfg!(target_arch = "wasm32") {
        for (i, c) in data.chunks_mut(chunk).enumerate() {
            f(i, c);
        }
        return;
    }
    let chunks: Vec<(usize, &mut [T])> = data.chunks_mut(chunk).enumerate().collect();
    let per = chunks.len().div_ceil(threads);
    let mut groups: Vec<Vec<(usize, &mut [T])>> = Vec::new();
    let mut it = chunks.into_iter().peekable();
    while it.peek().is_some() {
        groups.push(it.by_ref().take(per).collect());
    }
    std::thread::scope(|scope| {
        for group in groups {
            let f = &f;
            scope.spawn(move || {
                for (i, c) in group {
                    f(i, c);
                }
            });
        }
    });
}

/// One unit of work of [`for_each_chunk_pair_mut`]: chunk index and both chunks.
type ChunkPair<'a, A, B> = (usize, (&'a mut [A], &'a mut [B]));

/// Like [`for_each_chunk_mut`] over two slices chunked in lockstep: chunk `i` is
/// `a[i * chunk_a..]` together with `b[i * chunk_b..]`.
pub fn for_each_chunk_pair_mut<A, B, F>(
    a: &mut [A],
    b: &mut [B],
    chunk_a: usize,
    chunk_b: usize,
    threads: usize,
    f: F,
) where
    A: Send,
    B: Send,
    F: Fn(usize, &mut [A], &mut [B]) + Sync,
{
    let pairs: Vec<ChunkPair<'_, A, B>> = a
        .chunks_mut(chunk_a.max(1))
        .zip(b.chunks_mut(chunk_b.max(1)))
        .enumerate()
        .collect();
    if threads <= 1 || pairs.len() <= 1 || cfg!(target_arch = "wasm32") {
        for (i, (ca, cb)) in pairs {
            f(i, ca, cb);
        }
        return;
    }
    let per = pairs.len().div_ceil(threads);
    let mut groups: Vec<Vec<ChunkPair<'_, A, B>>> = Vec::new();
    let mut it = pairs.into_iter().peekable();
    while it.peek().is_some() {
        groups.push(it.by_ref().take(per).collect());
    }
    std::thread::scope(|scope| {
        for group in groups {
            let f = &f;
            scope.spawn(move || {
                for (i, (ca, cb)) in group {
                    f(i, ca, cb);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_is_ordered() {
        let v = map_indexed(100, 4, |i| i * 2);
        assert_eq!(v, (0..100).map(|i| i * 2).collect::<Vec<_>>());
    }

    #[test]
    fn chunks_cover_everything() {
        let mut v = vec![0usize; 1000];
        for_each_chunk_mut(&mut v, 64, 4, |ci, c| {
            for (j, x) in c.iter_mut().enumerate() {
                *x = ci * 64 + j;
            }
        });
        assert!(v.iter().enumerate().all(|(i, &x)| i == x));
    }

    #[test]
    fn chunk_pairs_stay_aligned() {
        let mut a = vec![0usize; 1000];
        let mut b = vec![0usize; 3000];
        for_each_chunk_pair_mut(&mut a, &mut b, 64, 192, 4, |ci, ca, cb| {
            for (j, x) in ca.iter_mut().enumerate() {
                *x = ci * 64 + j;
            }
            for (j, x) in cb.iter_mut().enumerate() {
                *x = (ci * 192 + j) / 3;
            }
        });
        assert!(a.iter().enumerate().all(|(i, &x)| i == x));
        assert!(b.iter().enumerate().all(|(i, &x)| i / 3 == x));
    }
}
