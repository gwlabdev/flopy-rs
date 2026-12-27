//! Which cells of a plan-view grid a polygon covers or a line crosses, and by how much.
//!
//! A polygon is clipped down a tree of cells: a branch whose box ends up
//! wholly covered takes its cells whole, one left empty is dropped, and only
//! the cells on the polygon's rim are clipped one by one.

use crate::error::{bad, Result};
use rayon::prelude::*;
use robust::{orient2d, Coord};

type P = [f64; 2];

/// A covered share of a cell, or a length relative to its size, smaller than this is rounding.
const SLIVER: f64 = 1e-9;
/// Cells per leaf, and the subtree size below which work stays on one thread.
const LEAF: usize = 8;
const SERIAL: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Bounds {
    min: P,
    max: P,
}

impl Bounds {
    const EMPTY: Bounds = Bounds {
        min: [f64::INFINITY; 2],
        max: [f64::NEG_INFINITY; 2],
    };

    fn of(points: &[P]) -> Bounds {
        points
            .iter()
            .fold(Bounds::EMPTY, |b, &p| b.join(Bounds { min: p, max: p }))
    }
    fn join(self, o: Bounds) -> Bounds {
        Bounds {
            min: [self.min[0].min(o.min[0]), self.min[1].min(o.min[1])],
            max: [self.max[0].max(o.max[0]), self.max[1].max(o.max[1])],
        }
    }
    fn holds(&self, p: P) -> bool {
        (0..2).all(|k| self.min[k] <= p[k] && p[k] <= self.max[k])
    }
    fn area(&self) -> f64 {
        (self.max[0] - self.min[0]) * (self.max[1] - self.min[1])
    }
    /// Width plus height.
    fn size(&self) -> f64 {
        self.max[0] - self.min[0] + self.max[1] - self.min[1]
    }
    /// Whether segment `pq` may touch the box: never a false no.
    fn may_touch(&self, p: P, q: P) -> bool {
        if (0..2).any(|k| p[k].max(q[k]) < self.min[k] || p[k].min(q[k]) > self.max[k]) {
            return false;
        }
        let d = [q[0] - p[0], q[1] - p[1]];
        let half = [0, 1].map(|k| (self.max[k] - self.min[k]) / 2.0);
        let away = [0, 1].map(|k| self.min[k] + half[k] - p[k]);
        let reach = d[0].abs() * half[1] + d[1].abs() * half[0];
        let slack = 1e-12
            * (d[0].abs() + d[1].abs())
            * (p[0].abs() + p[1].abs() + away[0].abs() + away[1].abs() + half[0] + half[1]);
        (d[0] * away[1] - d[1] * away[0]).abs() <= reach + slack
    }
}

enum Node {
    Leaf(Bounds, Vec<u32>),
    Branch(Bounds, usize, Box<(Node, Node)>),
}

impl Node {
    fn bounds(&self) -> Bounds {
        match self {
            Node::Leaf(b, _) | Node::Branch(b, _, _) => *b,
        }
    }

    fn build(ids: &mut [u32], boxes: &[Bounds]) -> Node {
        let bounds = ids
            .iter()
            .fold(Bounds::EMPTY, |b, &i| b.join(boxes[i as usize]));
        if ids.len() <= LEAF {
            return Node::Leaf(bounds, ids.to_vec());
        }
        let axis = usize::from(bounds.max[1] - bounds.min[1] > bounds.max[0] - bounds.min[0]);
        let middle = |i: &u32| boxes[*i as usize].min[axis] + boxes[*i as usize].max[axis];
        let (n, half) = (ids.len(), ids.len() / 2);
        ids.select_nth_unstable_by(half, |a, b| middle(a).total_cmp(&middle(b)));
        let (left, right) = ids.split_at_mut(half);
        let children = if n > SERIAL {
            rayon::join(|| Node::build(left, boxes), || Node::build(right, boxes))
        } else {
            (Node::build(left, boxes), Node::build(right, boxes))
        };
        Node::Branch(bounds, n, Box::new(children))
    }

    fn all(&self, out: &mut Vec<u32>) {
        match self {
            Node::Leaf(_, ids) => out.extend(ids),
            Node::Branch(_, _, children) => {
                children.0.all(out);
                children.1.all(out);
            }
        }
    }
}

/// Twice the signed area of a ring, measured from its first point (so the closing edge adds nothing).
fn doubled_area(ring: &[P]) -> f64 {
    let Some(&o) = ring.first() else { return 0.0 };
    ring.windows(2)
        .map(|w| (w[0][0] - o[0]) * (w[1][1] - o[1]) - (w[1][0] - o[0]) * (w[0][1] - o[1]))
        .sum()
}

fn area(rings: &[Vec<P>]) -> f64 {
    rings.iter().map(|r| doubled_area(r)).sum::<f64>() / 2.0
}

/// Sutherland-Hodgman against one half-plane: keep where `side(p) >= 0`.
///
/// A concave ring can come out with edges doubled along the cut; they add no area.
fn cut(ring: &[P], side: impl Fn(P) -> f64, meet: impl Fn(P, P, f64) -> P) -> Vec<P> {
    let mut out = Vec::with_capacity(ring.len() + 4);
    let Some(&last) = ring.last() else { return out };
    let (mut a, mut da) = (last, side(last));
    for &b in ring {
        let db = side(b);
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            out.push(meet(a, b, da / (da - db)));
        }
        if db >= 0.0 {
            out.push(b);
        }
        (a, da) = (b, db);
    }
    out
}

fn clip_to_box(rings: &[Vec<P>], b: &Bounds) -> Vec<Vec<P>> {
    let clip = |ring: &Vec<P>| {
        let mut ring = ring.clone();
        for axis in 0..2 {
            for (bound, sign) in [(b.min[axis], 1.0), (b.max[axis], -1.0)] {
                if ring.iter().all(|p| (p[axis] - bound) * sign >= 0.0) {
                    continue;
                }
                ring = cut(
                    &ring,
                    |p| (p[axis] - bound) * sign,
                    |p, q, t| {
                        // On the bound exactly: `Cover::of` compares with it.
                        let mut m = [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
                        m[axis] = bound;
                        m
                    },
                );
            }
        }
        ring
    };
    rings.iter().map(clip).filter(|r| r.len() > 2).collect()
}

/// How a polygon already clipped to a box fills it.
enum Cover {
    None,
    Whole,
    Part,
}

impl Cover {
    fn of(rings: &[Vec<P>], b: &Bounds) -> Cover {
        let on_rim =
            |p: P, q: P| (0..2).any(|k| p[k] == q[k] && (p[k] == b.min[k] || p[k] == b.max[k]));
        let crosses = rings
            .iter()
            .any(|r| (0..r.len()).any(|i| !on_rim(r[i], r[(i + 1) % r.len()])));
        if crosses {
            return Cover::Part;
        }
        // No edge inside the box: it is all in or all out.
        if area(rings) > 0.5 * b.area() {
            Cover::Whole
        } else {
            Cover::None
        }
    }
}

/// The stretch of a line inside one cell, as distances along the line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reach {
    pub cell: usize,
    pub start: f64,
    pub end: f64,
}

/// A plan-view grid ready to be intersected.
pub struct GridIndex {
    /// Cell rings as given, not closed.
    points: Vec<P>,
    offsets: Vec<usize>,
    /// Subtracted before any arithmetic, so UTM-sized coordinates keep their digits.
    origin: P,
    boxes: Vec<Bounds>,
    areas: Vec<f64>,
    root: Node,
}

impl GridIndex {
    /// Cell `i` is the ring `iverts[offsets[i]..offsets[i + 1]]`; a repeated closing vertex is fine.
    pub fn new(vertices: &[P], offsets: &[usize], iverts: &[usize]) -> Result<GridIndex> {
        let n = offsets.len().saturating_sub(1);
        if offsets.first() != Some(&0)
            || offsets.last() != Some(&iverts.len())
            || offsets.windows(2).any(|w| w[0] > w[1])
        {
            return bad("offsets must go from 0 to len(iverts) without decreasing");
        }
        if n > u32::MAX as usize {
            return bad("too many cells");
        }
        if let Some(v) = iverts.iter().find(|&&v| v >= vertices.len()) {
            return bad(format!("vertex {v} is outside 0..{}", vertices.len()));
        }
        if vertices.iter().flatten().any(|v| !v.is_finite()) {
            return bad("vertices must be finite");
        }
        let (mut points, mut starts) = (Vec::with_capacity(iverts.len()), vec![0]);
        for (i, w) in offsets.windows(2).enumerate() {
            let mut ring = &iverts[w[0]..w[1]];
            if ring.len() > 1 && ring.first() == ring.last() {
                ring = &ring[..ring.len() - 1];
            }
            if ring.len() < 3 {
                return bad(format!("cell {i} has fewer than 3 vertices"));
            }
            points.extend(ring.iter().map(|&v| vertices[v]));
            starts.push(points.len());
        }
        let whole = Bounds::of(&points);
        let origin = if n == 0 { [0.0; 2] } else { whole.min };
        let mut grid = GridIndex {
            points,
            offsets: starts,
            origin,
            boxes: Vec::new(),
            areas: Vec::new(),
            root: Node::Leaf(Bounds::EMPTY, Vec::new()),
        };
        let measured: Vec<(Bounds, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let ring = grid.local_ring(i);
                (Bounds::of(&ring), doubled_area(&ring).abs() / 2.0)
            })
            .collect();
        (grid.boxes, grid.areas) = measured.into_iter().unzip();
        let mut ids: Vec<u32> = (0..n as u32).collect();
        grid.root = Node::build(&mut ids, &grid.boxes);
        Ok(grid)
    }

    pub fn len(&self) -> usize {
        self.areas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.areas.is_empty()
    }

    fn local(&self, p: P) -> P {
        [p[0] - self.origin[0], p[1] - self.origin[1]]
    }

    fn ring(&self, i: usize) -> &[P] {
        &self.points[self.offsets[i]..self.offsets[i + 1]]
    }

    fn local_ring(&self, i: usize) -> Vec<P> {
        self.ring(i).iter().map(|&p| self.local(p)).collect()
    }

    /// `(cell, covered area)` in cell order, for a valid polygon or multipolygon.
    ///
    /// Each part is its exterior ring followed by its holes, in any direction.
    /// Self-crossing rings are not detected here.
    pub fn intersect_polygon(&self, parts: &[Vec<Vec<P>>]) -> Vec<(usize, f64)> {
        let mut rings = Vec::new();
        for part in parts {
            for (k, ring) in part.iter().enumerate() {
                let mut ring: Vec<P> = ring.iter().map(|&p| self.local(p)).collect();
                if ring.len() > 1 && ring.first() == ring.last() {
                    ring.pop();
                }
                // Exteriors add, holes subtract.
                if (doubled_area(&ring) < 0.0) == (k == 0) {
                    ring.reverse();
                }
                rings.push(ring);
            }
        }
        let mut found = self.descend(&self.root, &rings);
        found.par_sort_unstable_by_key(|f| f.0);
        found
    }

    fn descend(&self, node: &Node, rings: &[Vec<P>]) -> Vec<(usize, f64)> {
        let bounds = node.bounds();
        let rings = clip_to_box(rings, &bounds);
        match Cover::of(&rings, &bounds) {
            Cover::None => return Vec::new(),
            Cover::Whole => {
                let mut ids = Vec::new();
                node.all(&mut ids);
                return ids
                    .into_iter()
                    .map(|i| (i as usize, self.areas[i as usize]))
                    .collect();
            }
            Cover::Part => {}
        }
        match node {
            Node::Leaf(_, ids) => ids
                .iter()
                .filter_map(|&i| self.clip_cell(i as usize, &rings))
                .collect(),
            Node::Branch(_, n, children) => {
                let (left, right) = (
                    || self.descend(&children.0, &rings),
                    || self.descend(&children.1, &rings),
                );
                let (mut a, b) = if *n > SERIAL {
                    rayon::join(left, right)
                } else {
                    (left(), right())
                };
                a.extend(b);
                a
            }
        }
    }

    fn clip_cell(&self, i: usize, rings: &[Vec<P>]) -> Option<(usize, f64)> {
        let rings = clip_to_box(rings, &self.boxes[i]);
        let whole = self.areas[i];
        let covered = match Cover::of(&rings, &self.boxes[i]) {
            Cover::None => return None,
            Cover::Whole => whole,
            Cover::Part => {
                // Signed fan: right for non-convex cells too.
                let ring = self.local_ring(i);
                let fan = (1..ring.len() - 1)
                    .map(|k| clipped_by_triangle(&rings, [ring[0], ring[k], ring[k + 1]]));
                fan.sum::<f64>().abs()
            }
        };
        (covered > SLIVER * whole).then_some((i, covered.min(whole)))
    }

    /// The reaches of a line, in order along it; distances run on from one part to the next.
    ///
    /// A line that comes back to a cell gets a reach per visit. Along an edge
    /// between two cells, the lowest one takes it.
    pub fn intersect_line(&self, parts: &[Vec<P>]) -> Vec<Reach> {
        let mut out = Vec::new();
        let mut from = 0.0;
        for part in parts {
            let segments: Vec<(P, P, f64, f64)> = part
                .windows(2)
                .map(|w| {
                    let start = from;
                    from += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                    (w[0], w[1], start, from)
                })
                .collect();
            let pieces: Vec<Vec<Reach>> = segments
                .par_iter()
                .map(|&(p, q, start, end)| self.cross(p, q, start, end))
                .collect();
            let first = out.len();
            for r in join(pieces.into_iter().flatten(), |_| 0.0) {
                if r.end - r.start > SLIVER * self.boxes[r.cell].size() {
                    out.push(r);
                }
            }
            // Dropping a sliver can leave two reaches of one cell side by side.
            let kept = out.split_off(first);
            out.extend(join(kept.into_iter(), |cell| {
                4.0 * SLIVER * self.boxes[cell].size()
            }));
        }
        out
    }

    /// Reaches of one segment, cut at every cell edge it meets.
    fn cross(&self, p: P, q: P, start: f64, end: f64) -> Vec<Reach> {
        if p == q {
            return Vec::new();
        }
        let mut cuts = vec![0.0, 1.0];
        // Stretches that run along a cell's edge: no midpoint test can be trusted there.
        let mut along: Vec<(f64, f64, usize)> = Vec::new();
        let (lp, lq) = (self.local(p), self.local(q));
        let axis = usize::from((q[1] - p[1]).abs() > (q[0] - p[0]).abs());
        let mut stack = vec![&self.root];
        while let Some(node) = stack.pop() {
            if !node.bounds().may_touch(lp, lq) {
                continue;
            }
            let ids = match node {
                Node::Branch(_, _, children) => {
                    stack.extend([&children.0, &children.1]);
                    continue;
                }
                Node::Leaf(_, ids) => ids,
            };
            for &i in ids {
                let i = i as usize;
                if !self.boxes[i].may_touch(lp, lq) {
                    continue;
                }
                let ring = self.ring(i);
                for (k, &a) in ring.iter().enumerate() {
                    let b = ring[(k + 1) % ring.len()];
                    // Same order from both sides, so neighbours cut at the same place.
                    let (a, b) = if a <= b { (a, b) } else { (b, a) };
                    let (sa, sb) = (turn(p, q, a), turn(p, q, b));
                    if sa == 0.0 && sb == 0.0 {
                        let at = |v: P| ((v[axis] - p[axis]) / (q[axis] - p[axis])).clamp(0.0, 1.0);
                        let (s, e) = (at(a).min(at(b)), at(a).max(at(b)));
                        if s < e {
                            cuts.extend([s, e]);
                            along.push((s, e, i));
                        }
                    } else if (sa <= 0.0 || sb <= 0.0) && (sa >= 0.0 || sb >= 0.0) {
                        let (dp, dq) = (turn(a, b, p), turn(a, b, q));
                        if (dp <= 0.0 && dq >= 0.0) || (dp >= 0.0 && dq <= 0.0) {
                            cuts.push(dp / (dp - dq));
                        }
                    }
                }
            }
        }
        cuts.sort_unstable_by(f64::total_cmp);
        cuts.dedup();
        along.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let (mut next, mut open) = (0, Vec::new());
        let distance = |t: f64| {
            if t == 1.0 {
                end
            } else {
                start + t * (end - start)
            }
        };
        cuts.windows(2)
            .filter_map(|w| {
                let middle = (w[0] + w[1]) / 2.0;
                while next < along.len() && along[next].0 < middle {
                    open.push(along[next]);
                    next += 1;
                }
                open.retain(|s| s.1 > middle);
                let cell =
                    open.iter().map(|s| s.2).min().or_else(|| {
                        self.locate_one([0, 1].map(|k| p[k] + middle * (q[k] - p[k])))
                    })?;
                Some(Reach {
                    cell,
                    start: distance(w[0]),
                    end: distance(w[1]),
                })
            })
            .collect()
    }

    /// The lowest cell holding each point, edges included; `None` off the grid.
    pub fn locate(&self, points: &[P]) -> Vec<Option<usize>> {
        points.par_iter().map(|&p| self.locate_one(p)).collect()
    }

    fn locate_one(&self, p: P) -> Option<usize> {
        let (local, mut best) = (self.local(p), None);
        let mut stack = vec![&self.root];
        while let Some(node) = stack.pop() {
            if !node.bounds().holds(local) {
                continue;
            }
            match node {
                Node::Branch(_, _, children) => stack.extend([&children.0, &children.1]),
                Node::Leaf(_, ids) => {
                    for &i in ids {
                        let i = i as usize;
                        if best.is_none_or(|b| i < b)
                            && self.boxes[i].holds(local)
                            && holds(self.ring(i), p)
                        {
                            best = Some(i);
                        }
                    }
                }
            }
        }
        best
    }
}

/// Joins consecutive reaches of the same cell no further apart than `gap(cell)`.
fn join(reaches: impl Iterator<Item = Reach>, gap: impl Fn(usize) -> f64) -> Vec<Reach> {
    let mut out: Vec<Reach> = Vec::new();
    for r in reaches {
        match out.last_mut() {
            Some(last) if last.cell == r.cell && r.start - last.end <= gap(r.cell) => {
                last.end = r.end
            }
            _ => out.push(r),
        }
    }
    out
}

/// Signed area of the polygon inside a triangle; negative when the triangle runs clockwise.
fn clipped_by_triangle(rings: &[Vec<P>], mut t: [P; 3]) -> f64 {
    let turn = doubled_area(&t);
    if turn == 0.0 {
        return 0.0;
    }
    if turn < 0.0 {
        t.swap(1, 2);
    }
    let mut rings = rings.to_vec();
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        let side = |p: P| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        for ring in &mut rings {
            *ring = cut(ring, side, |p, q, t| {
                [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]
            });
        }
    }
    area(&rings) * turn.signum()
}

/// Positive when `c` is left of `ab`, zero only when exactly on its line.
fn turn(a: P, b: P, c: P) -> f64 {
    let [a, b, c] = [a, b, c].map(|q| Coord { x: q[0], y: q[1] });
    orient2d(a, b, c)
}

/// Exact point-in-ring, the ring itself included.
fn holds(ring: &[P], p: P) -> bool {
    let mut inside = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let turn = turn(a, b, p);
        if turn == 0.0 && Bounds::of(&[a, b]).holds(p) {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && (turn > 0.0) == (b[1] > a[1]) {
            inside = !inside;
        }
    }
    inside
}
