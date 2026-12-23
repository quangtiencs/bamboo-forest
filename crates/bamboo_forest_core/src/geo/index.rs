//! A static bounding-volume hierarchy over axis-aligned boxes (up to 3-D).
//!
//! Built once by recursive median splits on the longest axis of the box centres
//! (deterministic: ties are broken by item index), queried for the boxes
//! containing a point and for the nearest item by branch-and-bound.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// An axis-aligned box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl Aabb {
    /// Box with corners `lo` and `hi`.
    pub fn new(lo: [f64; 3], hi: [f64; 3]) -> Self {
        Self { lo, hi }
    }

    fn empty() -> Self {
        Self::new([f64::INFINITY; 3], [f64::NEG_INFINITY; 3])
    }

    fn union(&self, o: &Self) -> Self {
        let mut r = *self;
        for k in 0..3 {
            r.lo[k] = r.lo[k].min(o.lo[k]);
            r.hi[k] = r.hi[k].max(o.hi[k]);
        }
        r
    }

    /// Grow by `m` on every side.
    pub fn expand(&mut self, m: f64) {
        for k in 0..3 {
            self.lo[k] -= m;
            self.hi[k] += m;
        }
    }

    fn centre(&self, k: usize) -> f64 {
        0.5 * (self.lo[k] + self.hi[k])
    }

    /// True when `p` lies in the box (boundary included).
    pub fn contains(&self, p: [f64; 3]) -> bool {
        (0..3).all(|k| p[k] >= self.lo[k] && p[k] <= self.hi[k])
    }

    /// Euclidean distance from `p` to the box (zero inside).
    pub fn distance(&self, p: [f64; 3]) -> f64 {
        let mut s = 0.0;
        for k in 0..3 {
            let d = (self.lo[k] - p[k]).max(p[k] - self.hi[k]).max(0.0);
            s += d * d;
        }
        s.sqrt()
    }
}

/// Items per leaf.
const LEAF_SIZE: usize = 4;

#[derive(Debug, Clone)]
struct BvhNode {
    bbox: Aabb,
    /// Leaf: `items[start..start + count]`; inner node (`count == 0`): children
    /// `start` and `start + 1`.
    start: u32,
    count: u32,
}

/// A bounding-volume hierarchy over item boxes.
#[derive(Debug, Clone, Default)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    /// Item indices, grouped by leaf.
    items: Vec<u32>,
    boxes: Vec<Aabb>,
}

impl Bvh {
    /// Build over `boxes` (item `i` has box `boxes[i]`).
    pub fn new(boxes: Vec<Aabb>) -> Self {
        let mut items: Vec<u32> = (0..boxes.len() as u32).collect();
        let mut nodes = Vec::new();
        if !boxes.is_empty() {
            nodes.push(BvhNode {
                bbox: Aabb::empty(),
                start: 0,
                count: 0,
            });
            let mut stack = vec![(0usize, 0usize, boxes.len())];
            while let Some((node, lo, hi)) = stack.pop() {
                let bbox = items[lo..hi]
                    .iter()
                    .fold(Aabb::empty(), |b, &i| b.union(&boxes[i as usize]));
                if hi - lo <= LEAF_SIZE {
                    nodes[node] = BvhNode {
                        bbox,
                        start: lo as u32,
                        count: (hi - lo) as u32,
                    };
                    continue;
                }
                let mut cb = Aabb::empty();
                for &i in &items[lo..hi] {
                    let b = &boxes[i as usize];
                    let c = [b.centre(0), b.centre(1), b.centre(2)];
                    cb = cb.union(&Aabb::new(c, c));
                }
                let axis = (0..3)
                    .max_by(|&a, &b| (cb.hi[a] - cb.lo[a]).total_cmp(&(cb.hi[b] - cb.lo[b])))
                    .expect("three axes");
                let mid = (lo + hi) / 2;
                items[lo..hi].sort_by(|&a, &b| {
                    boxes[a as usize]
                        .centre(axis)
                        .total_cmp(&boxes[b as usize].centre(axis))
                        .then(a.cmp(&b))
                });
                let left = nodes.len();
                for _ in 0..2 {
                    nodes.push(BvhNode {
                        bbox: Aabb::empty(),
                        start: 0,
                        count: 0,
                    });
                }
                nodes[node] = BvhNode {
                    bbox,
                    start: left as u32,
                    count: 0,
                };
                stack.push((left, lo, mid));
                stack.push((left + 1, mid, hi));
            }
        }
        Self {
            nodes,
            items,
            boxes,
        }
    }

    /// Call `f(item)` for every item whose box contains `p`.
    pub fn for_each_containing(&self, p: [f64; 3], mut f: impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if !node.bbox.contains(p) {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for &i in &self.items[s..s + node.count as usize] {
                    if self.boxes[i as usize].contains(p) {
                        f(i as usize);
                    }
                }
            } else {
                stack.push(node.start as usize);
                stack.push(node.start as usize + 1);
            }
        }
    }

    /// Smallest `exact(item)` over all items and the item reaching it (the
    /// smallest such item on ties), pruning with `bound(box)`, which must never
    /// exceed `exact` of an item inside the box. `(infinity, None)` when empty.
    pub fn nearest(
        &self,
        bound: impl Fn(&Aabb) -> f64,
        exact: impl Fn(usize) -> f64,
    ) -> (f64, Option<usize>) {
        let mut best = (f64::INFINITY, None::<usize>);
        if self.nodes.is_empty() {
            return best;
        }
        let mut heap = BinaryHeap::new();
        heap.push(Entry(bound(&self.nodes[0].bbox), 0));
        // Boxes at exactly the best distance are still visited, so that ties are
        // resolved by item index whatever the traversal order.
        while let Some(Entry(d, n)) = heap.pop() {
            if d > best.0 {
                break;
            }
            let node = &self.nodes[n];
            if node.count > 0 {
                let s = node.start as usize;
                for &i in &self.items[s..s + node.count as usize] {
                    let i = i as usize;
                    if bound(&self.boxes[i]) <= best.0 {
                        let e = exact(i);
                        if e < best.0 || (e == best.0 && best.1.is_none_or(|b| i < b)) {
                            best = (e, Some(i));
                        }
                    }
                }
            } else {
                for c in [node.start as usize, node.start as usize + 1] {
                    let dc = bound(&self.nodes[c].bbox);
                    if dc <= best.0 {
                        heap.push(Entry(dc, c));
                    }
                }
            }
        }
        best
    }
}

/// Min-heap entry: (lower bound, node).
struct Entry(f64, usize);

impl PartialEq for Entry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queries_match_a_linear_scan() {
        let mut rng = crate::rng::Rng::new(1);
        let boxes: Vec<Aabb> = (0..300)
            .map(|_| {
                let (x, y) = (rng.next_f64() * 100.0, rng.next_f64() * 100.0);
                Aabb::new(
                    [x, y, 0.0],
                    [x + rng.next_f64() * 5.0, y + rng.next_f64() * 5.0, 0.0],
                )
            })
            .collect();
        let bvh = Bvh::new(boxes.clone());
        for _ in 0..100 {
            let p = [rng.next_f64() * 100.0, rng.next_f64() * 100.0, 0.0];
            let mut got = Vec::new();
            bvh.for_each_containing(p, |i| got.push(i));
            got.sort_unstable();
            let want: Vec<usize> = (0..boxes.len()).filter(|&i| boxes[i].contains(p)).collect();
            assert_eq!(got, want);
            let got = bvh.nearest(|b| b.distance(p), |i| boxes[i].distance(p));
            let brute = boxes
                .iter()
                .map(|b| b.distance(p))
                .fold(f64::INFINITY, f64::min);
            let first = (0..boxes.len()).find(|&i| boxes[i].distance(p) == brute);
            assert_eq!(got, (brute, first));
        }
        assert_eq!(
            Bvh::new(Vec::new()).nearest(|_| 0.0, |_| 0.0),
            (f64::INFINITY, None)
        );
        // Ties (here: every box contains the point) go to the smallest item.
        let same = Bvh::new(vec![Aabb::new([0.0; 3], [1.0, 1.0, 0.0]); 50]);
        assert_eq!(same.nearest(|_| 0.0, |_| 0.0), (0.0, Some(0)));
    }
}
