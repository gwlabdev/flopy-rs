//! Which cells of a plan-view grid a polygon covers, and by how much.
//!
//! The polygon is clipped down a tree of cells: a branch whose box ends up
//! wholly covered takes its cells whole, one left empty is dropped, and only
//! the cells on the polygon's rim are clipped one by one.

use crate::error::{bad, Result};
use rayon::prelude::*;
use robust::{orient2d, Coord};

type P = [f64; 2];

/// A covered share of a cell smaller than this is rounding, not overlap.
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

    /// The lowest cell holding each point, edges included; `None` off the grid.
    pub fn locate(&self, points: &[P]) -> Vec<Option<usize>> {
        points
            .par_iter()
            .map(|&p| {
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
            })
            .collect()
    }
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

/// Exact point-in-ring, the ring itself included.
fn holds(ring: &[P], p: P) -> bool {
    let c = |q: P| Coord { x: q[0], y: q[1] };
    let mut inside = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let turn = orient2d(c(a), c(b), c(p));
        if turn == 0.0 && Bounds::of(&[a, b]).holds(p) {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && (turn > 0.0) == (b[1] > a[1]) {
            inside = !inside;
        }
    }
    inside
}
