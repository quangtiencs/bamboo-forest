//! ONNX export of tree ensembles (`ai.onnx.ml.TreeEnsemble`, opset 5).
//!
//! The graph takes one `double` tensor `X` of shape `[N, n_features]` (categorical
//! features as their integer codes, missing values as NaN) and returns `double`
//! predictions of shape `[N, n_outputs]`, computed exactly as Bamboo does:
//! thresholds, leaf values and outputs are all `double`, missing values follow the
//! learned direction, categorical splits use set membership (`BRANCH_MEMBER`).
//!
//! * random forests: class probabilities / regression means;
//! * boosters: predictions on the response scale (the link is applied with the
//!   standard `Sigmoid`, `Softmax` or `Exp` operators); a second output `raw`
//!   holds the raw scores;
//! * standard isolation forests: `prediction` is `score_samples`
//!   (`-2^(-E[h] / c)`, from the summed path lengths with `Mul`, `Pow` and `Neg`)
//!   and `decision_function` subtracts the offset.
//!
//! Models whose prediction is not a plain tree ensemble (extended isolation
//! forests, density models, embeddings, probabilistic regression, boosters with
//! categorical target statistics) are rejected with [`BambooError::Unsupported`] rather than exported
//! approximately. A categorical code outside `[0, cardinality)` that is not NaN goes
//! to the right branch in ONNX, while Bamboo sends it in the missing direction:
//! encode missing categories as NaN.
//!
//! The protobuf encoding is written by hand (no dependency); field numbers follow
//! `onnx.proto` (IR version 10).

use crate::error::{BambooError, Result};
use crate::io::Model;
use crate::objective::Loss;
use crate::tree::{Split, SplitCondition, TreeModel};

const IR_VERSION: i64 = 10;
const OPSET_DEFAULT: i64 = 21;
const OPSET_ML: i64 = 5;

// TensorProto.DataType
const DT_UINT8: i64 = 2;
const DT_DOUBLE: i64 = 11;
// AttributeProto.AttributeType
const AT_INT: i64 = 2;
const AT_TENSOR: i64 = 4;
const AT_INTS: i64 = 7;
// TreeEnsemble node modes
const MODE_LEQ: u8 = 0;
const MODE_MEMBER: u8 = 6;

/// Minimal protobuf writer.
#[derive(Default)]
struct Pb(Vec<u8>);

impl Pb {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn key(&mut self, field: u32, wire: u8) {
        self.varint(u64::from(field << 3 | u32::from(wire)));
    }
    fn int(&mut self, field: u32, v: i64) {
        self.key(field, 0);
        self.varint(v as u64);
    }
    fn bytes(&mut self, field: u32, b: &[u8]) {
        self.key(field, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn string(&mut self, field: u32, s: &str) {
        self.bytes(field, s.as_bytes());
    }
    fn msg(&mut self, field: u32, m: Pb) {
        self.bytes(field, &m.0);
    }
    fn packed_ints(&mut self, field: u32, v: &[i64]) {
        let mut p = Pb::default();
        v.iter().for_each(|&x| p.varint(x as u64));
        self.bytes(field, &p.0);
    }
}

/// `TensorProto` with little-endian raw data.
fn tensor(dims: &[i64], data_type: i64, raw: Vec<u8>) -> Pb {
    let mut t = Pb::default();
    t.packed_ints(1, dims);
    t.int(2, data_type);
    t.bytes(9, &raw);
    t
}

fn doubles(v: &[f64]) -> Pb {
    tensor(
        &[v.len() as i64],
        DT_DOUBLE,
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

fn attr_int(name: &str, v: i64) -> Pb {
    let mut a = Pb::default();
    a.string(1, name);
    a.int(3, v);
    a.int(20, AT_INT);
    a
}

fn attr_ints(name: &str, v: &[i64]) -> Pb {
    let mut a = Pb::default();
    a.string(1, name);
    a.packed_ints(8, v);
    a.int(20, AT_INTS);
    a
}

fn attr_tensor(name: &str, t: Pb) -> Pb {
    let mut a = Pb::default();
    a.string(1, name);
    a.msg(5, t);
    a.int(20, AT_TENSOR);
    a
}

fn node(op: &str, domain: &str, inputs: &[&str], outputs: &[&str], attrs: Vec<Pb>) -> Pb {
    let mut n = Pb::default();
    inputs.iter().for_each(|i| n.string(1, i));
    outputs.iter().for_each(|o| n.string(2, o));
    n.string(3, outputs[0]);
    n.string(4, op);
    attrs.into_iter().for_each(|a| n.msg(5, a));
    if !domain.is_empty() {
        n.string(7, domain);
    }
    n
}

/// `ValueInfoProto` for a `double` matrix `[N, cols]`.
fn value_info(name: &str, cols: usize) -> Pb {
    let mut dim_n = Pb::default();
    dim_n.string(2, "N");
    let mut dim_c = Pb::default();
    dim_c.int(1, cols as i64);
    let mut shape = Pb::default();
    shape.msg(1, dim_n);
    shape.msg(1, dim_c);
    let mut tt = Pb::default();
    tt.int(1, DT_DOUBLE);
    tt.msg(2, shape);
    let mut ty = Pb::default();
    ty.msg(1, tt);
    let mut v = Pb::default();
    v.string(1, name);
    v.msg(2, ty);
    v
}

/// Flattened `TreeEnsemble` attributes.
#[derive(Default)]
struct Ensemble {
    roots: Vec<i64>,
    modes: Vec<u8>,
    features: Vec<i64>,
    splits: Vec<f64>,
    true_ids: Vec<i64>,
    true_leaf: Vec<i64>,
    false_ids: Vec<i64>,
    false_leaf: Vec<i64>,
    missing_true: Vec<i64>,
    members: Vec<f64>,
    leaf_targets: Vec<i64>,
    leaf_weights: Vec<f64>,
}

/// A child reference: an interior node or a leaf of the flattened arrays.
#[derive(Clone, Copy)]
enum Child {
    Node(i64),
    Leaf(i64),
}

impl Ensemble {
    fn add_leaf(&mut self, target: usize, weight: f64) -> Child {
        self.leaf_targets.push(target as i64);
        self.leaf_weights.push(weight);
        Child::Leaf(self.leaf_weights.len() as i64 - 1)
    }

    /// Append an interior node whose children are filled in later.
    fn add_node(&mut self, split: &Split) -> Result<usize> {
        let id = self.modes.len();
        self.features.push(i64::from(split.feature));
        self.missing_true.push(i64::from(split.default_left));
        match &split.condition {
            SplitCondition::Numerical { threshold, .. } => {
                self.modes.push(MODE_LEQ);
                self.splits.push(*threshold);
            }
            SplitCondition::Categorical { codes_left, .. } => {
                self.modes.push(MODE_MEMBER);
                self.splits.push(0.0);
                for (w, &word) in codes_left.words().iter().enumerate() {
                    for b in 0..64 {
                        if word >> b & 1 == 1 {
                            self.members.push((w * 64 + b) as f64);
                        }
                    }
                }
                self.members.push(f64::NAN);
            }
        }
        self.true_ids.push(0);
        self.true_leaf.push(0);
        self.false_ids.push(0);
        self.false_leaf.push(0);
        Ok(id)
    }

    fn set_children(&mut self, id: usize, left: Child, right: Child) {
        let (ti, tl) = match left {
            Child::Node(i) => (i, 0),
            Child::Leaf(i) => (i, 1),
        };
        let (fi, fl) = match right {
            Child::Node(i) => (i, 0),
            Child::Leaf(i) => (i, 1),
        };
        self.true_ids[id] = ti;
        self.true_leaf[id] = tl;
        self.false_ids[id] = fi;
        self.false_leaf[id] = fl;
    }

    /// Add `tree`'s values for `target` (output `target` of each leaf), scaled.
    fn add_tree(&mut self, tree: &TreeModel, target: usize, scale: f64, offset: f64) -> Result<()> {
        match tree {
            TreeModel::Standard(t) => {
                let k = t.n_outputs;
                let leaf_weight =
                    |leaf: u32| t.leaf_values[leaf as usize * k + target] * scale + offset;
                if t.nodes[0].split.is_none() {
                    // A single leaf: a split every row passes, both branches the leaf.
                    let leaf = self.add_leaf(target, leaf_weight(t.nodes[0].leaf));
                    let id = self.trivial_node();
                    self.set_children(id, leaf, leaf);
                    self.roots.push(id as i64);
                    return Ok(());
                }
                // Depth-first; ids of interior nodes are assigned on first visit.
                let mut ids = vec![usize::MAX; t.nodes.len()];
                let mut order = vec![0usize];
                while let Some(i) = order.pop() {
                    let n = &t.nodes[i];
                    let split = n.split.as_ref().expect("interior node");
                    ids[i] = self.add_node(split)?;
                    for c in [n.right, n.left] {
                        if t.nodes[c as usize].split.is_some() {
                            order.push(c as usize);
                        }
                    }
                }
                for (i, n) in t.nodes.iter().enumerate() {
                    if n.split.is_none() {
                        continue;
                    }
                    let mut child = |c: u32| {
                        let cn = &t.nodes[c as usize];
                        if cn.split.is_some() {
                            Child::Node(ids[c as usize] as i64)
                        } else {
                            self.add_leaf(target, leaf_weight(cn.leaf))
                        }
                    };
                    let (l, r) = (child(n.left), child(n.right));
                    self.set_children(ids[i], l, r);
                }
                self.roots.push(ids[0] as i64);
            }
            TreeModel::Oblivious(t) => {
                let k = t.n_outputs;
                let depth = t.splits.len();
                if depth == 0 {
                    let leaf = self.add_leaf(target, t.leaf_values[target] * scale + offset);
                    let id = self.trivial_node();
                    self.set_children(id, leaf, leaf);
                    self.roots.push(id as i64);
                    return Ok(());
                }
                // Expand into a complete binary tree; the path bits form the leaf index
                // (bit d set when going right at level d).
                let root = self.expand_oblivious(t, 0, 0, target, scale, offset, k)?;
                match root {
                    Child::Node(i) => self.roots.push(i),
                    Child::Leaf(_) => unreachable!("depth >= 1"),
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_oblivious(
        &mut self,
        t: &crate::tree::ObliviousTree,
        level: usize,
        prefix: usize,
        target: usize,
        scale: f64,
        offset: f64,
        k: usize,
    ) -> Result<Child> {
        if level == t.splits.len() {
            return Ok(self.add_leaf(target, t.leaf_values[prefix * k + target] * scale + offset));
        }
        let id = self.add_node(&t.splits[level])?;
        let left = self.expand_oblivious(t, level + 1, prefix, target, scale, offset, k)?;
        let right =
            self.expand_oblivious(t, level + 1, prefix | 1 << level, target, scale, offset, k)?;
        self.set_children(id, left, right);
        Ok(Child::Node(id as i64))
    }

    /// `x_0 <= +inf` with missing values tracked true: always the true branch.
    fn trivial_node(&mut self) -> usize {
        let id = self.modes.len();
        self.modes.push(MODE_LEQ);
        self.features.push(0);
        self.splits.push(f64::INFINITY);
        self.missing_true.push(1);
        self.true_ids.push(0);
        self.true_leaf.push(0);
        self.false_ids.push(0);
        self.false_leaf.push(0);
        id
    }

    fn into_node(self, n_targets: usize, output: &str) -> Pb {
        let mut attrs = vec![
            attr_int("aggregate_function", 1), // SUM
            attr_int("n_targets", n_targets as i64),
            attr_int("post_transform", 0), // NONE
            attr_ints("tree_roots", &self.roots),
            attr_tensor(
                "nodes_modes",
                tensor(&[self.modes.len() as i64], DT_UINT8, self.modes),
            ),
            attr_ints("nodes_featureids", &self.features),
            attr_tensor("nodes_splits", doubles(&self.splits)),
            attr_ints("nodes_truenodeids", &self.true_ids),
            attr_ints("nodes_trueleafs", &self.true_leaf),
            attr_ints("nodes_falsenodeids", &self.false_ids),
            attr_ints("nodes_falseleafs", &self.false_leaf),
            attr_ints("nodes_missing_value_tracks_true", &self.missing_true),
            attr_ints("leaf_targetids", &self.leaf_targets),
            attr_tensor("leaf_weights", doubles(&self.leaf_weights)),
        ];
        if !self.members.is_empty() {
            attrs.push(attr_tensor("membership_values", doubles(&self.members)));
        }
        node("TreeEnsemble", "ai.onnx.ml", &["X"], &[output], attrs)
    }
}

/// Serialise `model` as an ONNX model (see the module documentation).
pub fn to_onnx(model: &Model) -> Result<Vec<u8>> {
    let unsupported = |what: &str| {
        Err(BambooError::Unsupported(format!(
            "ONNX export is not available for {what}"
        )))
    };
    let mut ens = Ensemble::default();
    let mut nodes = Vec::new();
    let mut outputs = Vec::new();
    let n_features = match model {
        Model::Forest(f) => {
            let k = f.n_outputs();
            let scale = 1.0 / f.trees.len() as f64;
            for target in 0..k {
                for t in &f.trees {
                    ens.add_tree(t, target, scale, 0.0)?;
                }
            }
            nodes.push(ens.into_node(k, "prediction"));
            outputs.push(value_info("prediction", k));
            f.specs.len()
        }
        Model::Boost(b) => {
            if !b.cat_encoding.is_empty() {
                return unsupported("boosters with categorical target statistics");
            }
            let k = b.n_outputs();
            for target in 0..k {
                for (i, t) in b.trees.iter().enumerate() {
                    // The base score rides on the first tree's leaves.
                    let offset = if i == 0 { b.base_score[target] } else { 0.0 };
                    ens.add_tree(t, target, 1.0, offset)?;
                }
                if b.trees.is_empty() {
                    let leaf = ens.add_leaf(target, b.base_score[target]);
                    let id = ens.trivial_node();
                    ens.set_children(id, leaf, leaf);
                    ens.roots.push(id as i64);
                }
            }
            nodes.push(ens.into_node(k, "raw"));
            let link = match b.loss {
                Loss::BinaryLogLoss | Loss::CrossEntropy => Some(("Sigmoid", vec![])),
                Loss::MultiLogLoss { .. } => Some(("Softmax", vec![attr_int("axis", -1)])),
                Loss::Poisson | Loss::Gamma | Loss::Tweedie { .. } => Some(("Exp", vec![])),
                _ => None,
            };
            match link {
                Some((op, attrs)) => nodes.push(node(op, "", &["raw"], &["prediction"], attrs)),
                None => nodes.push(node("Identity", "", &["raw"], &["prediction"], vec![])),
            }
            outputs.push(value_info("prediction", k));
            outputs.push(value_info("raw", k));
            b.specs.len()
        }
        Model::Isolation(f) => {
            if !f.hyperplane_trees.is_empty() {
                return unsupported("extended isolation forests");
            }
            for t in &f.trees {
                ens.add_tree(t, 0, 1.0, 0.0)?;
            }
            nodes.push(ens.into_node(1, "path_sum"));
            let c = crate::models::isolation::average_path_length(f.max_samples as f64);
            let constant = |name: &str, v: f64| {
                node(
                    "Constant",
                    "",
                    &[],
                    &[name],
                    vec![attr_tensor("value", doubles(&[v]))],
                )
            };
            nodes.push(constant("scale", -1.0 / (f.trees.len() as f64 * c)));
            nodes.push(constant("two", 2.0));
            nodes.push(constant("offset", f.offset));
            nodes.push(node(
                "Mul",
                "",
                &["path_sum", "scale"],
                &["exponent"],
                vec![],
            ));
            nodes.push(node("Pow", "", &["two", "exponent"], &["power"], vec![]));
            nodes.push(node("Neg", "", &["power"], &["prediction"], vec![]));
            nodes.push(node(
                "Sub",
                "",
                &["prediction", "offset"],
                &["decision_function"],
                vec![],
            ));
            outputs.push(value_info("prediction", 1));
            outputs.push(value_info("decision_function", 1));
            f.specs.len()
        }
        Model::Embedding(_) => return unsupported("random trees embeddings"),
        Model::Density(_) => return unsupported("density models"),
        Model::TargetEncoder(_) => return unsupported("target encoders"),
        Model::FrequencyEncoder(_) => return unsupported("frequency encoders"),
        Model::ProbReg(_) => return unsupported("probabilistic regression"),
    };

    let mut graph = Pb::default();
    nodes.into_iter().for_each(|n| graph.msg(1, n));
    graph.string(2, "bamboo");
    graph.msg(11, value_info("X", n_features));
    outputs.into_iter().for_each(|o| graph.msg(12, o));

    let mut m = Pb::default();
    m.int(1, IR_VERSION);
    m.string(2, "bamboo");
    m.string(3, env!("CARGO_PKG_VERSION"));
    m.msg(7, graph);
    for (domain, version) in [("", OPSET_DEFAULT), ("ai.onnx.ml", OPSET_ML)] {
        let mut op = Pb::default();
        if !domain.is_empty() {
            op.string(1, domain);
        }
        op.int(2, version);
        m.msg(8, op);
    }
    Ok(m.0)
}
