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
}
