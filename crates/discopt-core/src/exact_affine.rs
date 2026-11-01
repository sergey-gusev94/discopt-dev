//! Bounded exact affine views of an immutable scalar source model.
//!
//! A context owns its detached source and never consults variable bounds during
//! extraction. All roots, projections and point checks share its work limits.
//! Refusal grants no authority to use an approximate alternative extractor.

use crate::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp,
    VarInfo,
};
use crate::presolve::fbbt::Interval;
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod label;
pub use label::{LabelInventory, LabelPreflight, LabelRootProof};

const LIMIT: i128 = (1i128 << 126) - 1;

/// An unavailable exact proof. None of these outcomes is a numerical fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A fully inspected operator is outside scalar affine arithmetic.
    NotAffine,
    /// Source identity, layout, graph or finite leaf validation failed.
    Source,
    /// A checked rational intermediate exceeds the fixed representation.
    Arithmetic,
    /// An exact value cannot be represented by a binary64 point coefficient.
    Export,
    /// The cumulative work, payload, depth or outer deadline was exhausted.
    Budget,
}

/// Exact operation outcome with a typed reason when proof is unavailable.
pub type Result<T> = std::result::Result<T, Refusal>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rational {
    n: i128,
    d: i128,
}

impl Rational {
    const ZERO: Self = Self { n: 0, d: 1 };
    const ONE: Self = Self { n: 1, d: 1 };

    fn new(n: i128, d: i128) -> Result<Self> {
        if n < -LIMIT || n > LIMIT || d == 0 || d < -LIMIT || d > LIMIT {
            return Err(Refusal::Arithmetic);
        }
        let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
        let (mut a, mut b) = (n.abs(), d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Ok(Self { n: n / a, d: d / a })
    }

    fn from_f64(x: f64) -> Result<Self> {
        if !x.is_finite() {
            return Err(Refusal::Source);
        }
        if x == 0.0 {
            return Ok(Self::ZERO);
        }
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 2047) as i32;
        let mut sig = (bits & ((1u64 << 52) - 1)) | if exp == 0 { 0 } else { 1u64 << 52 };
        let mut power = if exp == 0 { -1074 } else { exp - 1023 - 52 };
        let trailing = sig.trailing_zeros();
        sig >>= trailing;
        power += trailing as i32;
        let (n, d) = if power >= 0 {
            if power > 125 || (sig as i128) > (LIMIT >> power) {
                return Err(Refusal::Arithmetic);
            }
            ((sig as i128) << power, 1)
        } else {
            if -power > 125 {
                return Err(Refusal::Arithmetic);
            }
            (sig as i128, 1i128 << -power)
        };
        Self::new(if bits >> 63 != 0 { -n } else { n }, d)
    }

    fn export(self) -> Result<f64> {
        if self.n == 0 {
            return Ok(0.0);
        }
        if !(self.d as u128).is_power_of_two() {
            return Err(Refusal::Export);
        }
        let n = self.n.unsigned_abs();
        let trailing = n.trailing_zeros();
        let odd = n >> trailing;
        let width = 128 - odd.leading_zeros();
        if width > 53 {
            return Err(Refusal::Export);
        }
        let exponent = width as i32 - 1 + trailing as i32 - self.d.trailing_zeros() as i32;
        let significand = (odd as u64) << (53 - width);
        let bits = ((self.n < 0) as u64) << 63
            | ((exponent + 1023) as u64) << 52
            | (significand & ((1u64 << 52) - 1));
        let value = f64::from_bits(bits);
        if Self::from_f64(value)? != self {
            return Err(Refusal::Export);
        }
        Ok(value)
    }

    fn add(self, other: Self, work: &mut Work) -> Result<Self> {
        work.charge(1, 0)?;
        let a = self.n.checked_mul(other.d).ok_or(Refusal::Arithmetic)?;
        let b = other.n.checked_mul(self.d).ok_or(Refusal::Arithmetic)?;
        let d = self.d.checked_mul(other.d).ok_or(Refusal::Arithmetic)?;
        // Check unreduced intermediates, including cancellation cross-products.
        Self::new(a, 1)?;
        Self::new(b, 1)?;
        Self::new(d, 1)?;
        Self::new(a.checked_add(b).ok_or(Refusal::Arithmetic)?, d)
    }

    fn neg(self, work: &mut Work) -> Result<Self> {
        work.charge(1, 0)?;
        Self::new(-self.n, self.d)
    }

    fn mul(self, other: Self, work: &mut Work) -> Result<Self> {
        work.charge(1, 0)?;
        Self::new(
            self.n.checked_mul(other.n).ok_or(Refusal::Arithmetic)?,
            self.d.checked_mul(other.d).ok_or(Refusal::Arithmetic)?,
        )
    }

    fn div(self, other: Self, work: &mut Work) -> Result<Self> {
        work.charge(1, 0)?;
        Self::new(
            self.n.checked_mul(other.d).ok_or(Refusal::Arithmetic)?,
            self.d.checked_mul(other.n).ok_or(Refusal::Arithmetic)?,
        )
    }
}

#[derive(Default)]
struct Work {
    ops: usize,
    entries: usize,
    payload: usize,
    edges: usize,
    deadline: Option<Instant>,
}

impl Work {
    fn charge(&mut self, ops: usize, entries: usize) -> Result<()> {
        self.poll()?;
        let payload = entries.checked_mul(128).ok_or(Refusal::Budget)?;
        if ops > 1_000_000 - self.ops
            || entries > 262_144 - self.entries
            || payload > 32 * 1024 * 1024 - self.payload
        {
            return Err(Refusal::Budget);
        }
        self.ops += ops;
        self.entries += entries;
        self.payload += payload;
        Ok(())
    }
    fn reserve_payload(&mut self, ops: usize, payload: usize) -> Result<()> {
        self.poll()?;
        if payload > 32 * 1024 * 1024 - self.payload {
            return Err(Refusal::Budget);
        }
        self.charge(ops, 0)?;
        self.payload += payload;
        Ok(())
    }
    fn poll(&self) -> Result<()> {
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            Err(Refusal::Budget)
        } else {
            Ok(())
        }
    }
}

// Count the supported scalar model's actual copied buffers before ModelRepr::clone.
// The fixed node allowance includes a possible intern-table key/value; n-ary
// operands are copied both by nodes and by their structural keys when enabled.
// The reservation excludes allocator metadata, as does the operation budget.
fn reserve_model_copy_work(model: &ModelRepr, work: &mut Work) -> Result<()> {
    let mut bytes = std::mem::size_of::<ModelRepr>();
    let mut add = |len: usize, width: usize| -> Result<()> {
        bytes = bytes
            .checked_add(len.checked_mul(width).ok_or(Refusal::Budget)?)
            .ok_or(Refusal::Budget)?;
        Ok(())
    };
    for index in 0..model.arena.len() {
        work.charge(1, 0)?;
        add(1, std::mem::size_of::<ExprNode>() + 128)?;
        match model.arena.get(ExprId(index)) {
            ExprNode::Constant(_) | ExprNode::BinaryOp { .. } | ExprNode::UnaryOp { .. } => {}
            ExprNode::Variable { name, shape, .. } => {
                add(name.len(), 1)?;
                add(shape.len(), std::mem::size_of::<usize>())?;
            }
            ExprNode::FunctionCall { args, .. } | ExprNode::SumOver { terms: args } => {
                add(args.len(), std::mem::size_of::<ExprId>() * 2)?;
            }
            _ => return Err(Refusal::Source),
        }
    }
    for variable in &model.variables {
        work.charge(1, 0)?;
        add(1, std::mem::size_of::<VarInfo>())?;
        add(variable.name.len(), 1)?;
        add(variable.shape.len(), std::mem::size_of::<usize>())?;
        add(variable.lb.len(), std::mem::size_of::<f64>())?;
        add(variable.ub.len(), std::mem::size_of::<f64>())?;
    }
    for row in &model.constraints {
        work.charge(1, 0)?;
        add(1, std::mem::size_of::<ConstraintRepr>())?;
        add(row.name.as_ref().map_or(0, |name| name.len()), 1)?;
    }
    // Count block copies as well as source visits, including large strings.
    work.reserve_payload(bytes / 64 + usize::from(bytes % 64 != 0) + 1, bytes)
}

/// Exact domain-independent affine identity, usable only with its source context.
#[derive(Clone, Debug)]
struct Form {
    constant: Rational,
    terms: Vec<(usize, Rational)>,
}

/// Objective-only diagonal identity. The second form has zero constant and
/// stores monomial coefficients, not Hessian entries. Affine rows never use it.
#[derive(Clone, Debug)]
struct Diagonal {
    linear: Form,
    square: Form,
}

impl Diagonal {
    fn constant(x: Rational) -> Self {
        Self {
            linear: Form::constant(x),
            square: Form::constant(Rational::ZERO),
        }
    }
    fn copy(&self, work: &mut Work) -> Result<Self> {
        Ok(Self {
            linear: self.linear.copy(work)?,
            square: self.square.copy(work)?,
        })
    }
    fn scale(self, x: Rational, work: &mut Work) -> Result<Self> {
        Ok(Self {
            linear: self.linear.scale(x, work)?,
            square: self.square.scale(x, work)?,
        })
    }
    fn add(self, other: &Self, work: &mut Work) -> Result<Self> {
        Ok(Self {
            linear: self.linear.add(&other.linear, work)?,
            square: self.square.add(&other.square, work)?,
        })
    }
    fn is_constant(&self) -> bool {
        self.linear.terms.is_empty() && self.square.terms.is_empty()
    }
    fn monomial(&self) -> Option<(usize, Rational)> {
        if self.linear.constant.n != 0
            || !self.square.terms.is_empty()
            || self.linear.terms.len() != 1
        {
            return None;
        }
        self.linear.terms.iter().next().map(|&(j, a)| (j, a))
    }
    fn product(self, other: Self, work: &mut Work) -> Result<Self> {
        if self.is_constant() {
            return other.scale(self.linear.constant, work);
        }
        if other.is_constant() {
            return self.scale(other.linear.constant, work);
        }
        match (self.monomial(), other.monomial()) {
            (Some((j, a)), Some((k, b))) if j == k => {
                work.charge(1, 1)?;
                let mut out = Self::constant(Rational::ZERO);
                work.reserve_payload(1, std::mem::size_of::<(usize, Rational)>())?;
                out.square.terms = vec![(j, a.mul(b, work)?)];
                Ok(out)
            }
            _ => Err(Refusal::NotAffine),
        }
    }
}

/// Strict physical objective delivery: offset, sparse c, sparse diagonal Q.
pub type DiagonalView = (f64, Vec<(usize, f64)>, Vec<(usize, f64)>);

impl Form {
    fn constant(x: Rational) -> Self {
        Self {
            constant: x,
            terms: Vec::new(),
        }
    }
    // Sorted unique columns. Every owned buffer requests its full capacity
    // after charging it; merging never invokes an implicit growth policy.
    fn copy(&self, work: &mut Work) -> Result<Self> {
        work.charge(self.terms.len(), self.terms.len() + 1)?;
        work.reserve_payload(
            1,
            self.terms.len() * std::mem::size_of::<(usize, Rational)>(),
        )?;
        Ok(Self {
            constant: self.constant,
            terms: self.terms.to_vec(),
        })
    }
    fn scale(mut self, x: Rational, work: &mut Work) -> Result<Self> {
        self.constant = self.constant.mul(x, work)?;
        for (_, value) in &mut self.terms {
            *value = value.mul(x, work)?;
        }
        self.terms.retain(|(_, x)| x.n != 0);
        Ok(self)
    }
    fn add(self, other: &Self, work: &mut Work) -> Result<Self> {
        let constant = self.constant.add(other.constant, work)?;
        let capacity = self
            .terms
            .len()
            .checked_add(other.terms.len())
            .ok_or(Refusal::Budget)?;
        work.charge(capacity, capacity)?;
        work.reserve_payload(
            1,
            capacity
                .checked_mul(std::mem::size_of::<(usize, Rational)>())
                .ok_or(Refusal::Budget)?,
        )?;
        let mut terms = Vec::with_capacity(capacity);
        let (mut i, mut j) = (0, 0);
        while i < self.terms.len() || j < other.terms.len() {
            work.poll()?;
            if j == other.terms.len()
                || (i < self.terms.len() && self.terms[i].0 < other.terms[j].0)
            {
                terms.push(self.terms[i]);
                i += 1;
            } else if i == self.terms.len() || other.terms[j].0 < self.terms[i].0 {
                terms.push(other.terms[j]);
                j += 1;
            } else {
                let (column, a) = self.terms[i];
                let value = a.add(other.terms[j].1, work)?;
                if value.n != 0 {
                    terms.push((column, value));
                }
                i += 1;
                j += 1;
            }
        }
        Ok(Self { constant, terms })
    }
    /// Export exact point coefficients. No coefficient threshold is applied.
    fn numerical_view(&self) -> Result<(f64, Vec<(usize, f64)>)> {
        Ok((
            self.constant.export()?,
            self.terms
                .iter()
                .map(|&(j, a)| Ok((j, a.export()?)))
                .collect::<Result<_>>()?,
        ))
    }
}

// Affine values retain their rational point value until a numerical consumer
// needs export. Thus an unexportable intermediate in a cancellation chain does
// not force rounded DAG evaluation or poison an exactly exportable final value.
#[derive(Clone, Copy)]
enum CheckedPoint {
    Declined,
    Affine(Rational),
    Numerical(f64),
}

impl CheckedPoint {
    fn numerical(self) -> Result<Option<f64>> {
        match self {
            Self::Declined => Ok(None),
            Self::Affine(value) => Ok(Some(value.export()?)),
            Self::Numerical(value) => Ok(Some(value)),
        }
    }
    fn affine(self) -> Option<Rational> {
        match self {
            Self::Affine(value) => Some(value),
            _ => None,
        }
    }
    fn finite(value: f64) -> Self {
        if value.is_finite() {
            Self::Numerical(value)
        } else {
            Self::Declined
        }
    }
}

// Read one original edge without allocating or cloning an operand buffer.
fn checked_point_child(node: &ExprNode, index: usize) -> Option<ExprId> {
    match node {
        ExprNode::BinaryOp { left, right, .. } => match index {
            0 => Some(*left),
            1 => Some(*right),
            _ => None,
        },
        ExprNode::UnaryOp { operand, .. } => (index == 0).then_some(*operand),
        ExprNode::FunctionCall { args, .. } => args.get(index).copied(),
        ExprNode::SumOver { terms } => terms.get(index).copied(),
        _ => None,
    }
}

/// Complete outcome of one exact row projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Projection {
    /// Number of scalar bounds changed by this row's atomic delta.
    pub changes: usize,
    /// This row proves a constant contradiction or a newly empty intersection.
    pub contradiction: bool,
    /// The row has no nonzero variable coefficients.
    pub constant_row: bool,
}

/// One operation's exact authority, with an immutable source and cumulative budget.
/// Shared operation owner; every consumer keeps the same remaining allowance.
pub type SharedContext = Arc<Mutex<Context>>;

/// Cumulative charged work for this operation, including failed attempts.
#[derive(Clone, Copy, Debug)]
pub struct WorkStats {
    /// Checked scalar operations and charged source/capture visits.
    pub ops: usize,
    /// Coefficient entries copied, merged or explicitly reserved.
    pub entries: usize,
    /// Cumulative explicitly reserved payload bytes; excludes allocator metadata.
    pub payload: usize,
    /// Source/capture edges charged to this operation.
    pub edges: usize,
}

/// Detached source authority. Clones share this owner, never its domain vectors.
pub struct Context {
    model: Arc<ModelRepr>,
    refusal: Option<Refusal>,
    work: Work,
    memo: Vec<Option<Result<Form>>>,
    diagonal_memo: Option<Vec<Option<Result<Diagonal>>>>,
    active: Vec<bool>,
    height: Vec<usize>,
    source_edges: usize,
    label_publication_cost: (usize, usize, usize, usize),
}

impl Context {
    /// Validate original column blocks and reserve bounded extraction storage.
    /// The caller supplies the existing outer deadline; this function never resets it.
    pub fn new(model: &ModelRepr, deadline: Option<Instant>) -> Result<Self> {
        Self::new_with_capture(model, deadline, 0, 0, 0)
    }

    /// Admit a detached source with already consumed binding-capture work.
    /// Initial operation visits, edges and reserved payload enter the same
    /// allowance before native source cloning or eager root extraction.
    pub fn new_with_capture(
        model: &ModelRepr,
        deadline: Option<Instant>,
        initial_ops: usize,
        initial_edges: usize,
        initial_payload: usize,
    ) -> Result<Self> {
        let nodes = model.arena.len();
        if nodes > 16_384 || model.variables.len() > 16_384 || model.constraints.len() > 16_384 {
            return Err(Refusal::Budget);
        }
        if initial_edges > 65_536 || initial_payload > 32 * 1024 * 1024 {
            return Err(Refusal::Budget);
        }
        let mut work = Work {
            deadline,
            edges: initial_edges,
            payload: initial_payload,
            ..Work::default()
        };
        work.charge(initial_ops, 0)?;
        work.charge(
            nodes,
            nodes + model.variables.len() + model.constraints.len(),
        )?;
        let mut offset = 0usize;
        for v in &model.variables {
            work.poll()?;
            if v.offset != offset
                || v.size != 1
                || !v.shape.is_empty()
                || v.lb.len() != 1
                || v.ub.len() != 1
                || v.lb[0].is_nan()
                || v.ub[0].is_nan()
            {
                return Err(Refusal::Source);
            }
            offset = offset.checked_add(v.size).ok_or(Refusal::Source)?;
        }
        if offset != model.n_vars {
            return Err(Refusal::Source);
        }
        // Validate variable-size payloads before cloning the detached source.
        // Arrays/parameters/index layouts cannot hide arbitrarily large buffers
        // behind a small node count.
        let mut source_edges = 0usize;
        for i in 0..nodes {
            work.poll()?;
            let edges = match model.arena.get(ExprId(i)) {
                ExprNode::Constant(value) => {
                    work.charge(1, 0)?;
                    Rational::from_f64(*value)?;
                    0
                }
                ExprNode::Variable {
                    size, shape, index, ..
                } => {
                    if *size != 1 || !shape.is_empty() || *index >= model.variables.len() {
                        return Err(Refusal::Source);
                    }
                    0
                }
                ExprNode::BinaryOp { .. } => 2,
                ExprNode::UnaryOp { .. } => 1,
                ExprNode::FunctionCall { func, args } => {
                    let valid_arity = match func {
                        MathFunc::Centropy => args.len() == 2,
                        MathFunc::Min
                        | MathFunc::Max
                        | MathFunc::Prod
                        | MathFunc::Norm1
                        | MathFunc::Norm2
                        | MathFunc::NormInf => !args.is_empty(),
                        MathFunc::NormP(order) => *order >= 1 && !args.is_empty(),
                        _ => args.len() == 1,
                    };
                    if !valid_arity {
                        return Err(Refusal::Source);
                    }
                    args.len()
                }
                ExprNode::SumOver { terms } => terms.len(),
                _ => return Err(Refusal::Source),
            };
            source_edges = source_edges.checked_add(edges).ok_or(Refusal::Budget)?;
            if source_edges > 65_536 - work.edges {
                return Err(Refusal::Budget);
            }
        }
        for row in &model.constraints {
            work.charge(1, 0)?;
            Rational::from_f64(row.rhs)?;
        }
        work.edges += source_edges;
        reserve_model_copy_work(model, &mut work)?;
        work.poll()?;
        // Copy semantic source payload once, preserving every ExprId. The CSE
        // table is a construction cache, so do not duplicate its owned keys or
        // spare capacity into the detached operation source.
        let mut arena = ExprArena::with_capacity(nodes);
        for index in 0..nodes {
            work.poll()?;
            arena.add(model.arena.get(ExprId(index)).clone());
        }
        let detached = ModelRepr {
            arena,
            objective: model.objective,
            objective_sense: model.objective_sense,
            constraints: model.constraints.clone(),
            variables: model.variables.clone(),
            n_vars: model.n_vars,
        };
        let mut context = Self {
            model: Arc::new(detached),
            refusal: None,
            work,
            memo: vec![None; nodes],
            diagonal_memo: None,
            active: vec![false; nodes],
            height: vec![0; nodes],
            source_edges,
            label_publication_cost: (0, 0, 0, 0),
        };
        // Admission inspects every authoritative root before any consequence.
        // A later invalid row cannot hide behind an earlier contradiction.
        let source = Arc::clone(&context.model);
        for root in
            std::iter::once(source.objective).chain(source.constraints.iter().map(|row| row.body))
        {
            match context.extract(root) {
                Ok(_) | Err(Refusal::NotAffine) => {}
                Err(error) => return Err(error),
            }
        }
        context.poll()?;
        Ok(context)
    }

    /// The detached immutable native source. Python capture is owned by the binding.
    pub fn source(&self) -> &ModelRepr {
        &self.model
    }

    /// Validate actual source content before a shared owner grants consequences
    /// to another model. Only a private subset of the original scalar domain
    /// may differ; `true` means the original domain bytes also match.
    pub fn validate_model(
        &mut self,
        model: &ModelRepr,
        allow_private_domain: bool,
    ) -> Result<bool> {
        let result = self.validate_model_inner(model, allow_private_domain);
        self.retain(result)
    }

    fn validate_model_inner(
        &mut self,
        candidate: &ModelRepr,
        allow_private_domain: bool,
    ) -> Result<bool> {
        self.poll()?;
        let source = Arc::clone(&self.model);
        if candidate.n_vars != source.n_vars
            || candidate.variables.len() != source.variables.len()
            || candidate.constraints.len() != source.constraints.len()
            || candidate.arena.len() != source.arena.len()
            || candidate.objective != source.objective
            || candidate.objective_sense != source.objective_sense
        {
            return Err(Refusal::Source);
        }
        let mut original_domain = true;
        for (a, b) in candidate.variables.iter().zip(&source.variables) {
            self.work.charge(1 + b.name.len() / 64, 0)?;
            if a.name != b.name
                || a.var_type != b.var_type
                || a.offset != b.offset
                || a.size != b.size
                || a.shape != b.shape
                || a.lb.len() != 1
                || a.ub.len() != 1
                || a.lb[0].is_nan()
                || a.ub[0].is_nan()
                || a.lb[0] < b.lb[0]
                || a.ub[0] > b.ub[0]
            {
                return Err(Refusal::Source);
            }
            original_domain &=
                a.lb[0].to_bits() == b.lb[0].to_bits() && a.ub[0].to_bits() == b.ub[0].to_bits();
        }
        if !allow_private_domain && !original_domain {
            return Err(Refusal::Source);
        }
        for (a, b) in candidate.constraints.iter().zip(&source.constraints) {
            self.work
                .charge(1 + b.name.as_ref().map_or(0, |n| n.len()) / 64, 0)?;
            if a.body != b.body
                || a.sense != b.sense
                || a.rhs.to_bits() != b.rhs.to_bits()
                || a.name != b.name
            {
                return Err(Refusal::Source);
            }
        }
        for i in 0..source.arena.len() {
            self.work.charge(1, 0)?;
            let equal = match (candidate.arena.get(ExprId(i)), source.arena.get(ExprId(i))) {
                (ExprNode::Constant(a), ExprNode::Constant(b)) => a.to_bits() == b.to_bits(),
                (
                    ExprNode::Variable {
                        name: an,
                        index: ai,
                        size: az,
                        shape: ash,
                    },
                    ExprNode::Variable {
                        name: bn,
                        index: bi,
                        size: bz,
                        shape: bsh,
                    },
                ) => {
                    self.work.charge(1 + bn.len() / 64, 0)?;
                    an == bn && ai == bi && az == bz && ash == bsh
                }
                (
                    ExprNode::BinaryOp {
                        op: ao,
                        left: al,
                        right: ar,
                    },
                    ExprNode::BinaryOp {
                        op: bo,
                        left: bl,
                        right: br,
                    },
                ) => ao == bo && al == bl && ar == br,
                (
                    ExprNode::UnaryOp { op: ao, operand: a },
                    ExprNode::UnaryOp { op: bo, operand: b },
                ) => ao == bo && a == b,
                (
                    ExprNode::FunctionCall { func: af, args: aa },
                    ExprNode::FunctionCall { func: bf, args: ba },
                ) => {
                    self.work.charge(ba.len(), 0)?;
                    af == bf && aa == ba
                }
                (ExprNode::SumOver { terms: a }, ExprNode::SumOver { terms: b }) => {
                    self.work.charge(b.len(), 0)?;
                    a == b
                }
                _ => false,
            };
            if !equal {
                return Err(Refusal::Source);
            }
        }
        self.poll()?;
        Ok(original_domain)
    }

    /// Refusal of source/view authority survives every later consumer.
    pub fn refusal(&self) -> Option<Refusal> {
        self.refusal
    }

    /// Revoke publication authority at an owning source/domain boundary.
    /// The first stronger refusal stays sticky; structural non-affinity alone
    /// never poisons an otherwise admitted operation.
    pub fn refuse(&mut self, reason: Refusal) -> Refusal {
        if reason != Refusal::NotAffine {
            self.refusal.get_or_insert(reason);
        }
        self.refusal.unwrap_or(reason)
    }

    /// Read cumulative work without creating another allowance.
    pub fn stats(&self) -> WorkStats {
        WorkStats {
            ops: self.work.ops,
            entries: self.work.entries,
            payload: self.work.payload,
            edges: self.work.edges,
        }
    }

    /// Account for the binding's prechecked detached capture in this same
    /// operation. `nodes` counts charged capture visits (including row metadata);
    /// unique source nodes are validated separately at admission. Capture has no
    /// independent allowance or renewed deadline.
    pub fn charge_capture(&mut self, nodes: usize, edges: usize, payload: usize) -> Result<()> {
        let result = (|| {
            self.poll()?;
            if edges > 65_536 - self.work.edges || payload > 32 * 1024 * 1024 - self.work.payload {
                return Err(Refusal::Budget);
            }
            self.work.charge(nodes, 0)?;
            self.work.edges += edges;
            self.work.payload += payload;
            Ok(())
        })();
        self.retain(result)
    }

    /// Reserve one supported scalar model copy under this operation's remaining
    /// deadline, work and payload. Names, metadata and operand buffers are charged
    /// before the caller allocates; a resource refusal remains sticky.
    pub fn reserve_model_copy(&mut self, model: &ModelRepr) -> Result<()> {
        let result = self
            .poll()
            .and_then(|()| reserve_model_copy_work(model, &mut self.work));
        self.retain(result)
    }

    /// Bind the known remaining publication cost before label computation.
    /// The feasibility check includes later actual debits as well as this
    /// conservative reservation; no credit is spent or refunded afterward.
    pub fn prepare_label_publication(
        &mut self,
        ops: usize,
        entries: usize,
        bytes: usize,
        edges: usize,
    ) -> Result<()> {
        if edges > 65_536 - self.work.edges {
            return self.retain(Err(Refusal::Budget));
        }
        self.reserve_label_publication(ops, entries, bytes)?;
        self.label_publication_cost = (ops, entries, bytes, edges);
        Ok(())
    }

    /// Reserve known label publication entries, operations and explicit bytes
    /// on this owner before numeric storage. This is cost, never proof authority.
    pub fn reserve_label_publication(
        &mut self,
        ops: usize,
        entries: usize,
        bytes: usize,
    ) -> Result<()> {
        let result = self
            .work
            .charge(ops, entries)
            .and_then(|()| self.work.reserve_payload(0, bytes));
        self.retain(result)
    }

    /// Reserve a copy of this immutable source without borrowing it across a
    /// mutable owner call. The caller may clone source() only after success.
    pub fn reserve_source_copy(&mut self) -> Result<()> {
        let source = Arc::clone(&self.model);
        self.reserve_model_copy(&source)
    }

    /// Reserve private scalar-domain buffers before allocation. Each interval
    /// holds two f64 endpoints, so one pair of endpoint vectors is also one
    /// copy. Even an empty invocation consumes shared work; no limit is reset.
    pub fn reserve_intervals(&mut self, len: usize, copies: usize) -> Result<()> {
        let result = (|| {
            self.poll()?;
            let count = len.checked_mul(copies).ok_or(Refusal::Budget)?;
            let bytes = count
                .checked_mul(std::mem::size_of::<Interval>())
                .ok_or(Refusal::Budget)?;
            self.work
                .reserve_payload(count.checked_add(1).ok_or(Refusal::Budget)?, bytes)
        })();
        self.retain(result)
    }

    /// LP-ready exact row with rhs minus its exact constant. No f64
    /// subtraction or independent coefficient collector is authorized.
    pub fn exact_row_view(&mut self, row: usize) -> Result<(f64, Vec<(usize, f64)>)> {
        let result = (|| {
            self.poll()?;
            let c = self.model.constraints.get(row).ok_or(Refusal::Source)?;
            let (body, source_rhs) = (c.body, c.rhs);
            let form = self.extract(body)?;
            let rhs = Rational::from_f64(source_rhs)?
                .add(form.constant.neg(&mut self.work)?, &mut self.work)?
                .export()?;
            self.work
                .charge(form.terms.len() + 1, form.terms.len() + 1)?;
            let (_, terms) = form.numerical_view()?;
            self.poll()?;
            Ok((rhs, terms))
        })();
        self.retain(result)
    }

    /// A nested consumer may shorten the outer deadline, never reset it.
    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        if let Some(d) = deadline {
            self.work.deadline = Some(self.work.deadline.map_or(d, |old| old.min(d)));
        }
    }

    /// Check the latched refusal and earliest outer deadline before publication.
    pub fn poll(&self) -> Result<()> {
        if let Some(e) = self.refusal {
            return Err(e);
        }
        self.work.poll()
    }

    /// Remaining seconds on the earliest operation deadline, for backend handoff.
    /// None denotes no wall deadline. This query shares work and sticky refusal;
    /// it never starts a new allowance or grants hard preemption of a backend.
    pub fn remaining_time(&mut self) -> Result<Option<f64>> {
        let result = (|| {
            self.poll()?;
            self.work.charge(1, 0)?;
            match self.work.deadline {
                None => Ok(None),
                Some(deadline) => deadline
                    .checked_duration_since(Instant::now())
                    .filter(|remaining| !remaining.is_zero())
                    .map(|remaining| Some(remaining.as_secs_f64()))
                    .ok_or(Refusal::Budget),
            }
        })();
        self.retain(result)
    }

    fn retain<T>(&mut self, result: Result<T>) -> Result<T> {
        if let Err(e) = result {
            self.refuse(e);
        }
        result
    }

    /// Export one admitted scalar view, charging every exported map entry.
    pub fn affine_view(&mut self, root: ExprId) -> Result<(f64, Vec<(usize, f64)>)> {
        let result = (|| {
            self.poll()?;
            let form = self.extract(root)?;
            self.work
                .charge(form.terms.len() + 1, form.terms.len() + 1)?;
            let view = form.numerical_view()?;
            self.work.poll()?;
            Ok(view)
        })();
        self.retain(result)
    }

    /// Build numerical views from maximal affine subroots. Discarded inner
    /// cancellation chains need not individually export (2^53+1 may cancel).
    /// Source ids absent from the numerical graph map to usize::MAX.
    pub fn canonical_model(&mut self) -> Result<(ModelRepr, Vec<ExprId>)> {
        let result = self.canonical_model_inner();
        self.retain(result)
    }

    fn canonical_model_inner(&mut self) -> Result<(ModelRepr, Vec<ExprId>)> {
        self.poll()?;
        let source = Arc::clone(&self.model);
        self.work.charge(
            0,
            source.arena.len() * 2 + source.variables.len() + source.constraints.len(),
        )?;
        self.reserve_model_copy(&source)?;
        let mut out = (*source).clone();
        let mut mapping = vec![ExprId(usize::MAX); source.arena.len()];
        let roots: Vec<_> = std::iter::once(source.objective)
            .chain(source.constraints.iter().map(|r| r.body))
            .collect();
        for root in roots {
            self.work.charge(1, 1)?;
            let mut stack = vec![(root, false)];
            while let Some((id, done)) = stack.pop() {
                self.poll()?;
                if id.0 >= mapping.len() {
                    return Err(Refusal::Source);
                }
                if mapping[id.0].0 != usize::MAX {
                    continue;
                }
                match self.extract(id) {
                    Ok(form) => {
                        self.work
                            .charge(form.terms.len() + 1, 5 * form.terms.len() + 2)?;
                        let (constant, terms) = form.numerical_view()?;
                        let mut pieces = Vec::with_capacity(terms.len() + 1);
                        if constant != 0.0 || terms.is_empty() {
                            pieces.push(out.arena.add(ExprNode::Constant(constant)));
                        }
                        for (column, coefficient) in terms {
                            let v = source.variables.get(column).ok_or(Refusal::Source)?;
                            self.work
                                .reserve_payload(v.name.len() / 64 + 1, v.name.len())?;
                            let leaf = out.arena.add(ExprNode::Variable {
                                name: v.name.clone(),
                                index: column,
                                size: 1,
                                shape: vec![],
                            });
                            let term = if coefficient == 1.0 {
                                leaf
                            } else {
                                let c = out.arena.add(ExprNode::Constant(coefficient));
                                out.arena.add(ExprNode::BinaryOp {
                                    op: BinOp::Mul,
                                    left: c,
                                    right: leaf,
                                })
                            };
                            pieces.push(term);
                        }
                        mapping[id.0] = if pieces.len() == 1 {
                            pieces[0]
                        } else {
                            out.arena.add(ExprNode::SumOver { terms: pieces })
                        };
                    }
                    Err(Refusal::NotAffine) => {
                        let children = self.children(id)?;
                        if !done {
                            stack.push((id, true));
                            for child in children.into_iter().rev() {
                                stack.push((child, false));
                            }
                            continue;
                        }
                        self.work.charge(1, children.len() + 1)?;
                        let mapped = |child: ExprId| -> Result<ExprId> {
                            let m = *mapping.get(child.0).ok_or(Refusal::Source)?;
                            if m.0 == usize::MAX {
                                Err(Refusal::Source)
                            } else {
                                Ok(m)
                            }
                        };
                        let node = match source.arena.get(id) {
                            ExprNode::BinaryOp { op, left, right } => ExprNode::BinaryOp {
                                op: *op,
                                left: mapped(*left)?,
                                right: mapped(*right)?,
                            },
                            ExprNode::UnaryOp { op, operand } => ExprNode::UnaryOp {
                                op: *op,
                                operand: mapped(*operand)?,
                            },
                            ExprNode::FunctionCall { func, args } => ExprNode::FunctionCall {
                                func: *func,
                                args: args.iter().map(|a| mapped(*a)).collect::<Result<_>>()?,
                            },
                            _ => return Err(Refusal::Source),
                        };
                        mapping[id.0] = out.arena.add(node);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        out.objective = mapping[source.objective.0];
        for row in &mut out.constraints {
            row.body = mapping[row.body.0];
        }
        self.poll()?;
        Ok((out, mapping))
    }

    /// Derive a scalar form without bound substitution. Shared edges retain multiplicity.
    fn extract(&mut self, root: ExprId) -> Result<Form> {
        if self.memo.get(root.0).is_some_and(Option::is_some) {
            return self.copy(root);
        }
        let capacity = self.model.arena.len() + self.source_edges + 1;
        self.work
            .reserve_payload(1, capacity * std::mem::size_of::<(ExprId, bool, usize)>())?;
        let mut stack = Vec::with_capacity(capacity);
        stack.push((root, false, 0usize));
        while let Some((id, done, depth)) = stack.pop() {
            self.work.poll()?;
            if id.0 >= self.memo.len() {
                return Err(Refusal::Source);
            }
            if self.memo[id.0].is_some() {
                continue;
            }
            if done {
                self.active[id.0] = false;
                let children = self.children(id)?;
                let height = children
                    .iter()
                    .map(|c| self.height[c.0] + 1)
                    .max()
                    .unwrap_or(0);
                self.height[id.0] = height;
                if height > 1024 {
                    self.memo[id.0] = Some(Err(Refusal::Budget));
                    return Err(Refusal::Budget);
                }
                // A structurally nonlinear sibling cannot hide an invalid source.
                let refusal = children.iter().find_map(|c| match self.memo[c.0].as_ref() {
                    Some(Err(e)) if *e != Refusal::NotAffine => Some(*e),
                    _ => None,
                });
                let form = match refusal {
                    Some(e) => Err(e),
                    None => self.combine(id),
                };
                self.memo[id.0] = Some(form);
                continue;
            }
            if depth > 1024 {
                return Err(Refusal::Budget);
            }
            if self.active[id.0] {
                return Err(Refusal::Source);
            }
            self.active[id.0] = true;
            let children = self.children(id)?;
            if children.len() > 65_536 - self.work.edges {
                return Err(Refusal::Budget);
            }
            self.work.edges += children.len();
            self.work.charge(1, children.len() + 1)?;
            stack.push((id, true, depth));
            for child in children.into_iter().rev() {
                self.work.poll()?;
                stack.push((child, false, depth + 1));
            }
        }
        self.copy(root)
    }

    fn children(&mut self, id: ExprId) -> Result<Vec<ExprId>> {
        let source = Arc::clone(&self.model);
        let node = source.arena.get(id);
        let count = match node {
            ExprNode::BinaryOp { .. } | ExprNode::MatMul { .. } => 2,
            ExprNode::UnaryOp { .. } | ExprNode::Index { .. } | ExprNode::Sum { .. } => 1,
            ExprNode::FunctionCall { args, .. } => args.len(),
            ExprNode::SumOver { terms } => terms.len(),
            _ => 0,
        };
        if count > 65_536 - self.work.edges {
            return Err(Refusal::Budget);
        }
        self.work.charge(0, count)?;
        Ok(match node {
            ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
                vec![*left, *right]
            }
            ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => vec![*operand],
            ExprNode::Index { base, .. } => vec![*base],
            ExprNode::FunctionCall { args, .. } => args.clone(),
            ExprNode::SumOver { terms } => terms.clone(),
            _ => vec![],
        })
    }

    fn copy(&mut self, id: ExprId) -> Result<Form> {
        let form = self
            .memo
            .get(id.0)
            .and_then(|x| x.as_ref())
            .ok_or(Refusal::Source)?;
        match form {
            Ok(x) => x.copy(&mut self.work),
            Err(e) => Err(*e),
        }
    }

    fn combine(&mut self, id: ExprId) -> Result<Form> {
        let source = Arc::clone(&self.model);
        match source.arena.get(id) {
            ExprNode::Constant(x) => {
                self.work.charge(1, 1)?;
                Ok(Form::constant(Rational::from_f64(*x)?))
            }
            ExprNode::Variable {
                index, size, shape, ..
            } => {
                let v = source.variables.get(*index).ok_or(Refusal::Source)?;
                if *size != v.size || *shape != v.shape {
                    return Err(Refusal::Source);
                }
                self.work.charge(0, 2)?;
                let mut form = Form::constant(Rational::ZERO);
                self.work
                    .reserve_payload(1, std::mem::size_of::<(usize, Rational)>())?;
                form.terms = vec![(v.offset, Rational::ONE)];
                Ok(form)
            }
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => {
                let value = self.copy(*operand)?;
                value.scale(Rational { n: -1, d: 1 }, &mut self.work)
            }
            ExprNode::BinaryOp { op, left, right } => {
                // Inspect both children before any constant-zero shortcut.
                let a = self.copy(*left);
                let b = self.copy(*right);
                // A source/arithmetic refusal is stronger than structural non-affinity.
                let (a, b) = match (a, b) {
                    (Err(e), _) if e != Refusal::NotAffine => return Err(e),
                    (_, Err(e)) if e != Refusal::NotAffine => return Err(e),
                    (a, b) => (a?, b?),
                };
                match op {
                    BinOp::Add => a.add(&b, &mut self.work),
                    BinOp::Sub => {
                        let b = b.scale(Rational { n: -1, d: 1 }, &mut self.work)?;
                        a.add(&b, &mut self.work)
                    }
                    BinOp::Mul if a.terms.is_empty() => b.scale(a.constant, &mut self.work),
                    BinOp::Mul if b.terms.is_empty() => a.scale(b.constant, &mut self.work),
                    BinOp::Div if b.terms.is_empty() && b.constant.n != 0 => {
                        let scale = Rational::ONE.div(b.constant, &mut self.work)?;
                        a.scale(scale, &mut self.work)
                    }
                    BinOp::Div if b.terms.is_empty() && b.constant.n == 0 => Err(Refusal::Source),
                    _ => Err(Refusal::NotAffine),
                }
            }
            ExprNode::SumOver { terms } => {
                let mut sum = Form::constant(Rational::ZERO);
                for term in terms {
                    let value = self.copy(*term)?;
                    sum = sum.add(&value, &mut self.work)?;
                }
                Ok(sum)
            }
            ExprNode::Parameter { .. }
            | ExprNode::ConstantArray(..)
            | ExprNode::Index { .. }
            | ExprNode::MatMul { .. }
            | ExprNode::Sum { .. } => Err(Refusal::Source),
            _ => Err(Refusal::NotAffine),
        }
    }

    fn diagonal_copy(&mut self, id: ExprId) -> Result<Diagonal> {
        match self
            .diagonal_memo
            .as_ref()
            .and_then(|m| m.get(id.0))
            .and_then(|v| v.as_ref())
        {
            Some(Ok(value)) => value.copy(&mut self.work),
            Some(Err(e)) => Err(*e),
            None => Err(Refusal::Source),
        }
    }

    fn diagonal(&mut self) -> Result<Diagonal> {
        self.poll()?;
        if self.diagonal_memo.is_none() {
            let n = self.model.arena.len();
            self.work
                .reserve_payload(n + 1, n * std::mem::size_of::<Option<Result<Diagonal>>>())?;
            self.diagonal_memo = Some(vec![None; n]);
        }
        // Source admission already validated cycles, heights and all children.
        // This second memo has the same lifetime and cumulative allowance.
        if self.diagonal_memo.as_ref().unwrap()[self.model.objective.0].is_some() {
            return self.diagonal_copy(self.model.objective);
        }
        let capacity = self.model.arena.len() + self.source_edges + 1;
        self.work
            .reserve_payload(1, capacity * std::mem::size_of::<(ExprId, bool)>())?;
        let mut stack = Vec::with_capacity(capacity);
        stack.push((self.model.objective, false));
        while let Some((id, done)) = stack.pop() {
            self.poll()?;
            if self.diagonal_memo.as_ref().unwrap()[id.0].is_some() {
                continue;
            }
            let children = self.children(id)?;
            if !done {
                if children.len() > 65_536 - self.work.edges {
                    return Err(Refusal::Budget);
                }
                self.work.edges += children.len();
                self.work.charge(1, children.len() + 1)?;
                stack.push((id, true));
                for child in children.into_iter().rev() {
                    stack.push((child, false));
                }
                continue;
            }
            // Inspect every child, including unsupported operators and exponents,
            // before arithmetic or zero/cancellation can erase any of them.
            let refusal = children
                .iter()
                .filter_map(
                    |c| match self.diagonal_memo.as_ref().unwrap()[c.0].as_ref().unwrap() {
                        Err(e) => Some(*e),
                        _ => None,
                    },
                )
                .max_by_key(|e| usize::from(*e != Refusal::NotAffine));
            let value = if let Some(e) = refusal {
                Err(e)
            } else {
                self.combine_diagonal(id)
            };
            self.diagonal_memo.as_mut().unwrap()[id.0] = Some(value);
        }
        self.diagonal_copy(self.model.objective)
    }

    fn combine_diagonal(&mut self, id: ExprId) -> Result<Diagonal> {
        let source = Arc::clone(&self.model);
        match source.arena.get(id) {
            ExprNode::Constant(x) => Ok(Diagonal::constant(Rational::from_f64(*x)?)),
            ExprNode::Variable { index, .. } => {
                self.work.charge(1, 1)?;
                let mut out = Diagonal::constant(Rational::ZERO);
                self.work
                    .reserve_payload(1, std::mem::size_of::<(usize, Rational)>())?;
                out.linear.terms = vec![(source.variables[*index].offset, Rational::ONE)];
                Ok(out)
            }
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => self
                .diagonal_copy(*operand)?
                .scale(Rational { n: -1, d: 1 }, &mut self.work),
            ExprNode::BinaryOp { op, left, right } => {
                let a = self.diagonal_copy(*left)?;
                let b = self.diagonal_copy(*right)?;
                match op {
                    BinOp::Add => a.add(&b, &mut self.work),
                    BinOp::Sub => a.add(
                        &b.scale(Rational { n: -1, d: 1 }, &mut self.work)?,
                        &mut self.work,
                    ),
                    BinOp::Mul => a.product(b, &mut self.work),
                    BinOp::Div if b.is_constant() && b.linear.constant.n != 0 => a.scale(
                        Rational::ONE.div(b.linear.constant, &mut self.work)?,
                        &mut self.work,
                    ),
                    BinOp::Div if b.is_constant() => Err(Refusal::Source),
                    BinOp::Pow
                        if matches!(source.arena.get(*right), ExprNode::Constant(x) if *x == 2.0)
                            && a.monomial().is_some() =>
                    {
                        let other = a.copy(&mut self.work)?;
                        a.product(other, &mut self.work)
                    }
                    _ => Err(Refusal::NotAffine),
                }
            }
            ExprNode::SumOver { terms } => {
                let mut sum = Diagonal::constant(Rational::ZERO);
                for term in terms {
                    sum = sum.add(&self.diagonal_copy(*term)?, &mut self.work)?;
                }
                Ok(sum)
            }
            _ => Err(Refusal::NotAffine),
        }
    }

    /// First pilot: minimization in original coordinates only. Convexity is
    /// checked after exact collection; no bounds or binary substitutions enter.
    pub fn diagonal_view(&mut self) -> Result<DiagonalView> {
        let result = (|| {
            let form = self.diagonal()?;
            if self.model.objective_sense != crate::expr::ObjectiveSense::Minimize
                || form.square.terms.iter().any(|(_, a)| a.n < 0)
            {
                return Err(Refusal::NotAffine);
            }
            self.work
                .charge(1, form.linear.terms.len() + form.square.terms.len() + 1)?;
            let (d, c) = form.linear.numerical_view()?;
            let two = Rational { n: 2, d: 1 };
            let mut q = Vec::with_capacity(form.square.terms.len());
            for (j, a) in form.square.terms {
                q.push((j, a.mul(two, &mut self.work)?.export()?));
            }
            self.poll()?;
            Ok((d, c, q))
        })();
        self.retain(result)
    }

    /// Explicit numerical objective API: binary64 multiply/add in original
    /// column order on strictly exported canonical coefficients. This is an RN
    /// numerical primal, not strict rational export or an exact upper witness.
    pub fn diagonal_value(&mut self, point: &[f64]) -> Result<f64> {
        let result = (|| {
            if point.len() != self.model.n_vars || point.iter().any(|x| !x.is_finite()) {
                return Err(Refusal::Source);
            }
            let (d, c, q) = self.diagonal_view()?;
            self.work.charge(point.len() + c.len() + q.len() + 1, 0)?;
            let mut value = d;
            for (j, a) in c {
                value += a * point[j];
            }
            for (j, a) in q {
                value += (0.5 * a * point[j]) * point[j];
            }
            if !value.is_finite() {
                return Err(Refusal::Arithmetic);
            }
            self.poll()?;
            Ok(value)
        })();
        self.retain(result)
    }

    fn point_rational(&mut self, root: ExprId, point: &[f64]) -> Result<Rational> {
        self.poll()?;
        if point.len() != self.model.n_vars {
            return Err(Refusal::Source);
        }
        let form = self.extract(root)?;
        let mut value = form.constant;
        for &(column, coefficient) in &form.terms {
            let x = Rational::from_f64(*point.get(column).ok_or(Refusal::Source)?)?;
            value = value.add(coefficient.mul(x, &mut self.work)?, &mut self.work)?;
        }
        self.work.poll()?;
        Ok(value)
    }

    /// Exact scalar value, with exact-or-refuse point export.
    pub fn point_value(&mut self, root: ExprId, point: &[f64]) -> Result<f64> {
        let result = self.point_rational(root, point).and_then(|v| v.export());
        self.retain(result)
    }

    /// Check point definedness on every reachable child of the original source.
    /// Affine node values and partial-domain decisions use exact point arithmetic.
    /// Some is a finite approximate numerical value, never a nonlinear certificate.
    /// None means invalid/unsupported point domain; it proves no infeasibility.
    /// Strong source/arithmetic/export/resource refusals remain sticky.
    pub fn checked_value(&mut self, root: ExprId, point: &[f64]) -> Result<Option<f64>> {
        let result = self.checked_value_inner(root, point);
        self.retain(result)
    }

    fn checked_value_inner(&mut self, root: ExprId, point: &[f64]) -> Result<Option<f64>> {
        self.poll()?;
        let source = Arc::clone(&self.model);
        let nodes = source.arena.len();
        if root.0 >= nodes || point.len() != source.n_vars {
            return Err(Refusal::Source);
        }
        self.work.charge(point.len() + 1, 0)?;
        for value in point {
            self.poll()?;
            if !value.is_finite() {
                return Ok(None);
            }
        }
        // Reserve values, visit states and bounded-depth frames before allocation.
        // No point cache survives this call or crosses to another candidate point.
        self.work.charge(nodes, 2 * nodes + 1)?;
        let mut values = vec![CheckedPoint::Declined; nodes];
        let mut state = vec![0u8; nodes];
        let mut stack = Vec::with_capacity(nodes.min(1025));
        state[root.0] = 1;
        stack.push((root, 0usize));
        while let Some(&(id, next)) = stack.last() {
            self.work.charge(1, 0)?;
            let node = source.arena.get(id);
            if let Some(child) = checked_point_child(node, next) {
                stack.last_mut().ok_or(Refusal::Source)?.1 += 1;
                if child.0 >= nodes {
                    return Err(Refusal::Source);
                }
                match state[child.0] {
                    0 => {
                        if stack.len() >= 1025 {
                            return Err(Refusal::Budget);
                        }
                        state[child.0] = 1;
                        stack.push((child, 0));
                    }
                    1 => return Err(Refusal::Source),
                    _ => {}
                }
                continue;
            }
            // Inspect all children, including siblings of a declined child.
            // A constant parent or a zero exponent cannot hide undefined source.
            let mut declined = false;
            let mut index = 0;
            while let Some(child) = checked_point_child(node, index) {
                self.work.charge(1, 0)?;
                declined |= matches!(values[child.0], CheckedPoint::Declined);
                index += 1;
            }
            let checked = if declined {
                CheckedPoint::Declined
            } else {
                match self.point_rational(id, point) {
                    Ok(value) => CheckedPoint::Affine(value),
                    Err(Refusal::NotAffine) => self.checked_nonlinear_value(node, &values)?,
                    Err(reason) => return Err(reason),
                }
            };
            values[id.0] = checked;
            state[id.0] = 2;
            stack.pop();
        }
        let value = values[root.0].numerical()?;
        self.poll()?;
        Ok(value)
    }

    fn checked_nonlinear_value(
        &mut self,
        node: &ExprNode,
        values: &[CheckedPoint],
    ) -> Result<CheckedPoint> {
        self.work.charge(1, 0)?;
        let child = |id: ExprId| values.get(id.0).copied().ok_or(Refusal::Source);
        let value = match node {
            ExprNode::BinaryOp { op, left, right } => {
                let left = child(*left)?;
                let right = child(*right)?;
                if *op == BinOp::Div && !right.affine().is_some_and(|value| value.n != 0) {
                    return Ok(CheckedPoint::Declined);
                }
                if *op == BinOp::Pow {
                    let admitted = match right.affine() {
                        Some(exponent) if exponent.d == 1 && exponent.n > 0 => true,
                        Some(exponent) => left.affine().is_some_and(|base| {
                            if exponent.d == 1 {
                                base.n != 0
                            } else if exponent.n > 0 {
                                base.n >= 0
                            } else {
                                base.n > 0
                            }
                        }),
                        None => false,
                    };
                    if !admitted {
                        return Ok(CheckedPoint::Declined);
                    }
                }
                let (Some(a), Some(b)) = (left.numerical()?, right.numerical()?) else {
                    return Ok(CheckedPoint::Declined);
                };
                match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => a / b,
                    BinOp::Pow => a.powf(b),
                }
            }
            ExprNode::UnaryOp { op, operand } => {
                let Some(value) = child(*operand)?.numerical()? else {
                    return Ok(CheckedPoint::Declined);
                };
                match op {
                    UnOp::Neg => -value,
                    UnOp::Abs => value.abs(),
                }
            }
            ExprNode::SumOver { terms } => {
                let mut sum = 0.0;
                for term in terms {
                    self.work.charge(1, 0)?;
                    let Some(value) = child(*term)?.numerical()? else {
                        return Ok(CheckedPoint::Declined);
                    };
                    sum += value;
                    if !sum.is_finite() {
                        return Ok(CheckedPoint::Declined);
                    }
                }
                sum
            }
            ExprNode::FunctionCall { func, args } => {
                if args.is_empty() {
                    return Ok(CheckedPoint::Declined);
                }
                if matches!(
                    func,
                    MathFunc::Min
                        | MathFunc::Max
                        | MathFunc::Prod
                        | MathFunc::Norm1
                        | MathFunc::Norm2
                        | MathFunc::NormInf
                        | MathFunc::NormP(_)
                ) {
                    if matches!(func, MathFunc::NormP(0)) {
                        return Ok(CheckedPoint::Declined);
                    }
                    let mut result = match func {
                        MathFunc::Min => f64::INFINITY,
                        MathFunc::Max => f64::NEG_INFINITY,
                        MathFunc::Prod => 1.0,
                        _ => 0.0,
                    };
                    for arg in args {
                        self.work.charge(1, 0)?;
                        let Some(value) = child(*arg)?.numerical()? else {
                            return Ok(CheckedPoint::Declined);
                        };
                        result = match func {
                            MathFunc::Min => result.min(value),
                            MathFunc::Max => result.max(value),
                            MathFunc::Prod => result * value,
                            MathFunc::Norm1 => result + value.abs(),
                            MathFunc::Norm2 => result.hypot(value),
                            MathFunc::NormInf => result.max(value.abs()),
                            MathFunc::NormP(order) => result + value.abs().powf(*order as f64),
                            _ => return Err(Refusal::Source),
                        };
                        if !result.is_finite() {
                            return Ok(CheckedPoint::Declined);
                        }
                    }
                    return Ok(CheckedPoint::finite(match func {
                        MathFunc::NormP(order) => result.powf(1.0 / (*order as f64)),
                        _ => result,
                    }));
                }
                let argument = child(args[0])?;
                if *func == MathFunc::Centropy {
                    if args.len() != 2 {
                        return Ok(CheckedPoint::Declined);
                    }
                    let second = child(args[1])?;
                    if !argument.affine().is_some_and(|value| value.n >= 0)
                        || !second.affine().is_some_and(|value| value.n > 0)
                    {
                        return Ok(CheckedPoint::Declined);
                    }
                    let (Some(a), Some(b)) = (argument.numerical()?, second.numerical()?) else {
                        return Ok(CheckedPoint::Declined);
                    };
                    return Ok(CheckedPoint::finite(crate::expr::centropy(a, b)));
                }
                if args.len() != 1 {
                    return Ok(CheckedPoint::Declined);
                }
                let domain = match func {
                    MathFunc::Log | MathFunc::Log2 | MathFunc::Log10 => {
                        argument.affine().is_some_and(|v| v.n > 0)
                    }
                    MathFunc::Sqrt | MathFunc::Entropy => {
                        argument.affine().is_some_and(|v| v.n >= 0)
                    }
                    MathFunc::Log1p => argument.affine().is_some_and(|v| v.n > -v.d),
                    MathFunc::Asin | MathFunc::Acos => {
                        argument.affine().is_some_and(|v| v.n >= -v.d && v.n <= v.d)
                    }
                    MathFunc::Acosh => argument.affine().is_some_and(|v| v.n >= v.d),
                    MathFunc::Atanh => argument.affine().is_some_and(|v| v.n > -v.d && v.n < v.d),
                    // No point theorem for tangent poles is added by this owner.
                    MathFunc::Tan => false,
                    _ => true,
                };
                if !domain {
                    return Ok(CheckedPoint::Declined);
                }
                if *func == MathFunc::Sign {
                    if let Some(value) = argument.affine() {
                        return Ok(CheckedPoint::Numerical(value.n.signum() as f64));
                    }
                }
                let Some(a) = argument.numerical()? else {
                    return Ok(CheckedPoint::Declined);
                };
                match func {
                    MathFunc::Exp => a.exp(),
                    MathFunc::Log => a.ln(),
                    MathFunc::Log2 => a.log2(),
                    MathFunc::Log10 => a.log10(),
                    MathFunc::Sqrt => a.sqrt(),
                    MathFunc::Sin => a.sin(),
                    MathFunc::Cos => a.cos(),
                    MathFunc::Atan => a.atan(),
                    MathFunc::Sinh => a.sinh(),
                    MathFunc::Cosh => a.cosh(),
                    MathFunc::Asin => a.asin(),
                    MathFunc::Acos => a.acos(),
                    MathFunc::Tanh => a.tanh(),
                    MathFunc::Asinh => a.asinh(),
                    MathFunc::Acosh => a.acosh(),
                    MathFunc::Atanh => a.atanh(),
                    MathFunc::Erf => libm::erf(a),
                    MathFunc::Log1p => a.ln_1p(),
                    MathFunc::Sigmoid => 0.5 + 0.5 * (0.5 * a).tanh(),
                    MathFunc::Softplus => a.max(0.0) + (-a.abs()).exp().ln_1p(),
                    MathFunc::Entropy => crate::expr::xlogx(a),
                    MathFunc::Abs => a.abs(),
                    MathFunc::Sign => {
                        if a > 0.0 {
                            1.0
                        } else if a < 0.0 {
                            -1.0
                        } else {
                            0.0
                        }
                    }
                    _ => return Ok(CheckedPoint::Declined),
                }
            }
            _ => return Err(Refusal::Source),
        };
        Ok(CheckedPoint::finite(value))
    }

    /// Strict original-row verdict. No floating tolerance or rounded residual
    /// participates, and a nonexportable residual can still be compared exactly.
    pub fn point_row(&mut self, row: usize, point: &[f64]) -> Result<bool> {
        let result = (|| {
            let c = self.model.constraints.get(row).ok_or(Refusal::Source)?;
            let (body, sense, source_rhs) = (c.body, c.sense, c.rhs);
            let value = self.point_rational(body, point)?;
            let rhs = Rational::from_f64(source_rhs)?;
            let residual = value.add(rhs.neg(&mut self.work)?, &mut self.work)?;
            self.poll()?;
            Ok(match sense {
                ConstraintSense::Eq => residual.n == 0,
                ConstraintSense::Le => residual.n <= 0,
                ConstraintSense::Ge => residual.n >= 0,
            })
        })();
        self.retain(result)
    }

    /// Compute exact signed rest extrema and publish one entire row delta atomically.
    /// Nonrepresentable projected endpoints retain the incoming weaker endpoint.
    pub fn project(&mut self, row: usize, bounds: &mut [Interval]) -> Result<Projection> {
        let result = self.project_inner(row, bounds);
        if matches!(result, Err(Refusal::Budget)) {
            self.refusal.get_or_insert(Refusal::Budget);
        }
        result
    }

    fn project_inner(&mut self, row: usize, bounds: &mut [Interval]) -> Result<Projection> {
        self.poll()?;
        if bounds.len() != self.model.n_vars {
            return Err(Refusal::Source);
        }
        let source = Arc::clone(&self.model);
        let c = source
            .constraints
            .get(row)
            .ok_or(Refusal::Source)
            .map_err(|error| self.refuse(error))?;
        let form = self.extract(c.body).map_err(|error| self.refuse(error))?;
        let rhs = Rational::from_f64(c.rhs).map_err(|error| self.refuse(error))?;
        if form.terms.is_empty() {
            let difference = form
                .constant
                .add(rhs.neg(&mut self.work)?, &mut self.work)?;
            let contradiction = match c.sense {
                ConstraintSense::Eq => difference.n != 0,
                ConstraintSense::Le => difference.n > 0,
                ConstraintSense::Ge => difference.n < 0,
            };
            self.work.poll()?;
            return Ok(Projection {
                changes: 0,
                contradiction,
                constant_row: true,
            });
        }
        let mut products = Vec::new();
        self.work.charge(0, form.terms.len() * 8 + 2)?;
        for &(column, coefficient) in &form.terms {
            let b = bounds.get(column).ok_or(Refusal::Source)?;
            if b.lo > b.hi {
                return Err(Refusal::Source);
            }
            let lo = Rational::from_f64(b.lo)?;
            let hi = Rational::from_f64(b.hi)?;
            let (lo, hi) = if coefficient.n > 0 {
                (lo, hi)
            } else {
                (hi, lo)
            };
            products.push((
                column,
                coefficient,
                coefficient.mul(lo, &mut self.work)?,
                coefficient.mul(hi, &mut self.work)?,
            ));
        }
        let mut prefix = vec![(form.constant, form.constant)];
        for &(_, _, lo, hi) in &products {
            let prev = *prefix.last().ok_or(Refusal::Source)?;
            prefix.push((
                prev.0.add(lo, &mut self.work)?,
                prev.1.add(hi, &mut self.work)?,
            ));
        }
        let mut suffix = (Rational::ZERO, Rational::ZERO);
        let mut delta = Vec::new();
        for (i, &(column, coefficient, lo, hi)) in products.iter().enumerate().rev() {
            let rest_lo = prefix[i].0.add(suffix.0, &mut self.work)?;
            let rest_hi = prefix[i].1.add(suffix.1, &mut self.work)?;
            let mut b = bounds[column];
            for (enabled, rest, upper) in [
                (c.sense != ConstraintSense::Ge, rest_lo, coefficient.n > 0),
                (c.sense != ConstraintSense::Le, rest_hi, coefficient.n < 0),
            ] {
                if enabled {
                    let endpoint = rhs
                        .add(rest.neg(&mut self.work)?, &mut self.work)?
                        .div(coefficient, &mut self.work)?;
                    match endpoint.export() {
                        Ok(x) => {
                            if upper {
                                b.hi = b.hi.min(x);
                            } else {
                                b.lo = b.lo.max(x);
                            }
                        }
                        Err(Refusal::Export) => {}
                        Err(e) => return Err(e),
                    }
                }
            }
            if b.lo != bounds[column].lo || b.hi != bounds[column].hi {
                delta.push((column, b));
            }
            suffix = (
                suffix.0.add(lo, &mut self.work)?,
                suffix.1.add(hi, &mut self.work)?,
            );
        }
        self.work.poll()?;
        let count = delta.len();
        let contradiction = delta
            .iter()
            .any(|(column, b)| bounds[*column].lo <= bounds[*column].hi && b.lo > b.hi);
        for (column, b) in delta {
            bounds[column] = b;
        }
        Ok(Projection {
            changes: count,
            contradiction,
            constant_row: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintRepr, ExprArena, ObjectiveSense, VarInfo, VarType};

    fn model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![10.0],
            }],
            n_vars: 1,
        }
    }

    fn binary(m: &mut ModelRepr, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
        m.arena.add(ExprNode::BinaryOp { op, left, right })
    }

    #[test]
    fn diagonal_exact_collection_and_affine_rows_have_separate_grammars() {
        let mut m = model();
        let x = m.objective;
        let six = m.arena.add(ExprNode::Constant(6.0));
        let scaled = binary(&mut m, BinOp::Mul, six, x);
        m.objective = binary(&mut m, BinOp::Mul, scaled, x);
        let mut ctx = Context::new(&m, None).unwrap();
        assert_eq!(ctx.affine_view(m.objective), Err(Refusal::NotAffine));
        assert_eq!(ctx.diagonal_view().unwrap(), (0.0, vec![], vec![(0, 12.0)]));
        assert_eq!(ctx.diagonal_value(&[0.5]).unwrap(), 1.5);
        assert_eq!(ctx.affine_view(m.objective), Err(Refusal::NotAffine));
    }

    #[test]
    fn diagonal_memo_cannot_renew_work_or_bypass_expiry() {
        let mut m = model();
        let x = m.objective;
        m.objective = binary(&mut m, BinOp::Mul, x, x);
        let mut ctx = Context::new(&m, None).unwrap();
        ctx.diagonal_view().unwrap();
        ctx.work.ops = 1_000_000;
        assert_eq!(ctx.diagonal_view(), Err(Refusal::Budget));
        ctx.work.ops = 0;
        assert_eq!(ctx.diagonal_value(&[1.0]), Err(Refusal::Budget));
        let mut ctx = Context::new(&m, None).unwrap();
        ctx.diagonal_view().unwrap();
        ctx.set_deadline(Some(Instant::now()));
        assert_eq!(ctx.diagonal_view(), Err(Refusal::Budget));
    }

    #[test]
    fn diagonal_hessian_doubling_checks_intermediate_range() {
        let mut m = model();
        let x = m.objective;
        let a = m.arena.add(ExprNode::Constant(2.0f64.powi(125)));
        let square = binary(&mut m, BinOp::Mul, x, x);
        m.objective = binary(&mut m, BinOp::Mul, a, square);
        let mut ctx = Context::new(&m, None).unwrap();
        assert_eq!(ctx.diagonal_view(), Err(Refusal::Arithmetic));
        assert_eq!(ctx.diagonal_value(&[0.0]), Err(Refusal::Arithmetic));
    }

    #[test]
    fn cancellation_nonzero_and_aliases_preserve_original_rows() {
        let mut m = model();
        let x = m.objective;
        let large = m.arena.add(ExprNode::Constant(9007199254740992.0));
        let shared = binary(&mut m, BinOp::Mul, large, x);
        let a = binary(&mut m, BinOp::Add, shared, x);
        let b = binary(&mut m, BinOp::Sub, a, shared);
        let zero = binary(&mut m, BinOp::Sub, b, x);
        let tiny = m.arena.add(ExprNode::Constant(2.0f64.powi(-54)));
        let tiny_x = binary(&mut m, BinOp::Mul, tiny, x);
        let nonzero = binary(&mut m, BinOp::Add, zero, tiny_x);
        m.constraints.push(ConstraintRepr {
            body: zero,
            sense: ConstraintSense::Eq,
            rhs: 0.0,
            name: Some("original".into()),
        });
        let mut ctx = Context::new(&m, None).unwrap();
        assert_eq!(
            ctx.extract(zero).unwrap().numerical_view().unwrap(),
            (0.0, vec![])
        );
        assert_eq!(
            ctx.extract(nonzero).unwrap().numerical_view().unwrap(),
            (0.0, vec![(0, 2.0f64.powi(-54))])
        );
        assert_eq!(ctx.point_value(nonzero, &[1.0]).unwrap(), 2.0f64.powi(-54));
        let mut bounds = vec![Interval::new(0.0, 10.0)];
        assert_eq!(ctx.project(0, &mut bounds).unwrap().changes, 0);
        assert_eq!(bounds[0].hi, 10.0);
        assert_eq!(m.constraints[0].body, zero);
    }

    #[test]
    fn backend_remaining_time_shares_shortening_work_and_expiry_refusal() {
        let source = model();
        let mut owner = Context::new(&source, None).unwrap();
        assert_eq!(owner.remaining_time().unwrap(), None);
        let used = owner.stats().ops;
        owner.set_deadline(Some(Instant::now() + std::time::Duration::from_secs(5)));
        let short = owner.remaining_time().unwrap().unwrap();
        assert!(short > 0.0 && short <= 5.0);
        owner.set_deadline(Some(Instant::now() + std::time::Duration::from_secs(60)));
        assert!(owner.remaining_time().unwrap().unwrap() <= short);
        assert!(owner.stats().ops > used);
        owner.set_deadline(Some(Instant::now()));
        assert_eq!(owner.remaining_time(), Err(Refusal::Budget));
        assert_eq!(owner.refusal(), Some(Refusal::Budget));
        assert_eq!(
            owner.point_value(source.objective, &[0.0]),
            Err(Refusal::Budget)
        );
    }

    #[test]
    fn rational_and_export_boundaries_are_refusals() {
        let mut w = Work::default();
        let third = Rational::ONE
            .div(Rational::from_f64(3.0).unwrap(), &mut w)
            .unwrap();
        assert_eq!(third.export(), Err(Refusal::Export));
        let large = Rational::from_f64(9007199254740992.0).unwrap();
        assert_eq!(
            large.add(Rational::ONE, &mut w).unwrap().export(),
            Err(Refusal::Export)
        );
        for x in [f64::MAX, f64::from_bits(1), f64::INFINITY, f64::NAN] {
            assert!(Rational::from_f64(x).is_err());
        }
        for x in [-0.0, 1.0, -1.0, 2.0f64.powi(-125), 2.0f64.powi(125), 1.5] {
            assert_eq!(Rational::from_f64(x).unwrap().export().unwrap(), x);
        }
        assert_eq!(
            Rational::new(LIMIT, 2)
                .unwrap()
                .div(Rational::new(LIMIT, 2).unwrap(), &mut w),
            Err(Refusal::Arithmetic)
        );
    }

    #[test]
    fn signed_projection_and_atomic_refusal() {
        for sign in [-1.0, 1.0] {
            let mut m = model();
            let x = m.objective;
            let coefficient = m.arena.add(ExprNode::Constant(sign * 3.0));
            let body = binary(&mut m, BinOp::Mul, coefficient, x);
            m.constraints.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: sign,
                name: None,
            });
            let mut ctx = Context::new(&m, None).unwrap();
            let mut bounds = vec![Interval::new(0.0, 10.0)];
            assert_eq!(ctx.project(0, &mut bounds).unwrap().changes, 0); // 1/3 cannot be fixed to its nearest float.
            assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        }
        let mut m = model();
        m.constraints.push(ConstraintRepr {
            body: m.objective,
            sense: ConstraintSense::Eq,
            rhs: 2.0,
            name: None,
        });
        let mut ctx = Context::new(&m, Some(Instant::now())).err();
        assert_eq!(ctx.take(), Some(Refusal::Budget));
        let mut ctx = Context::new(&m, None).unwrap();
        let mut bounds = vec![Interval::new(0.0, f64::INFINITY)];
        assert_eq!(ctx.project(0, &mut bounds), Err(Refusal::Source));
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, f64::INFINITY));
    }

    #[test]
    fn unsupported_children_do_not_disappear_behind_zero() {
        let mut m = model();
        let zero = m.arena.add(ExprNode::Constant(0.0));
        let undefined = binary(&mut m, BinOp::Div, zero, zero);
        let product = binary(&mut m, BinOp::Mul, zero, undefined);
        let mut ctx = Context::new(&m, None).unwrap();
        assert_eq!(ctx.extract(product).unwrap_err(), Refusal::Source);
    }

    #[test]
    fn exact_rest_extrema_keep_tiny_and_cancelling_contributions() {
        for activity_case in [false, true] {
            let mut m = model();
            for i in 1..if activity_case { 3 } else { 2 } {
                m.variables.push(VarInfo {
                    name: format!("v{i}"),
                    var_type: VarType::Continuous,
                    offset: i,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![0.0],
                });
                m.n_vars += 1;
            }
            let x = m.objective;
            let y = m.arena.add(ExprNode::Variable {
                name: "y".into(),
                index: 1,
                size: 1,
                shape: vec![],
            });
            let body;
            let mut bounds;
            if activity_case {
                let z = m.arena.add(ExprNode::Variable {
                    name: "z".into(),
                    index: 2,
                    size: 1,
                    shape: vec![],
                });
                let c = m.arena.add(ExprNode::Constant(9007199254740992.0));
                let cz = binary(&mut m, BinOp::Mul, c, z);
                let xy = binary(&mut m, BinOp::Add, x, y);
                body = binary(&mut m, BinOp::Sub, xy, cz);
                bounds = vec![
                    Interval::new(0.0, 1.0),
                    Interval::new(9007199254740992.0, 9007199254740992.0),
                    Interval::new(1.0, 1.0),
                ];
            } else {
                let c = m.arena.add(ExprNode::Constant(2.0f64.powi(-54)));
                let cy = binary(&mut m, BinOp::Mul, c, y);
                body = binary(&mut m, BinOp::Add, x, cy);
                bounds = vec![
                    Interval::new(0.0, 1.0),
                    Interval::new(-2.0f64.powi(54), -2.0f64.powi(54)),
                ];
            }
            m.constraints.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            });
            let mut ctx = Context::new(&m, None).unwrap();
            ctx.project(0, &mut bounds).unwrap();
            let expected = if activity_case { 0.0 } else { 1.0 };
            assert_eq!((bounds[0].lo, bounds[0].hi), (expected, expected));
        }
    }

    #[test]
    fn row_refusal_is_atomic_after_an_earlier_candidate_delta() {
        let mut m = model();
        let x = m.objective;
        m.variables.push(VarInfo {
            name: "y".into(),
            var_type: VarType::Continuous,
            offset: 1,
            size: 1,
            shape: vec![],
            lb: vec![0.0],
            ub: vec![1.0],
        });
        m.n_vars = 2;
        let y = m.arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let body = binary(&mut m, BinOp::Add, x, y);
        m.constraints.push(ConstraintRepr {
            body,
            sense: ConstraintSense::Le,
            rhs: 1.0,
            name: None,
        });
        let mut ctx = Context::new(&m, None).unwrap();
        let form = ctx.extract(body).unwrap();
        let mut bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 10.0)];
        // Exhaust during projection, after all source extraction has completed.
        // Every possible interrupted step must leave the whole row unchanged.
        for remaining in 0..24 {
            let mut ctx = Context::new(&m, None).unwrap();
            ctx.memo[body.0] = Some(Ok(form.clone()));
            ctx.work.ops = 1_000_000 - remaining;
            let result = ctx.project(0, &mut bounds);
            if result == Err(Refusal::Budget) {
                assert_eq!((bounds[0].hi, bounds[1].hi), (10.0, 10.0));
            } else {
                assert!(result.is_ok());
                bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 10.0)];
            }
        }
    }

    #[test]
    fn memoized_subgraphs_cannot_bypass_root_depth_limits() {
        let mut m = model();
        let mut root = m.objective;
        for _ in 0..1000 {
            root = m.arena.add(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand: root,
            });
        }
        let suffix = root;
        for _ in 0..1000 {
            root = m.arena.add(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand: root,
            });
        }
        let mut ctx = Context::new(&m, None).unwrap();
        assert!(ctx.affine_view(suffix).is_ok());
        assert_eq!(ctx.affine_view(root), Err(Refusal::Budget));
        let mut ctx = Context::new(&m, None).unwrap();
        assert_eq!(ctx.affine_view(root), Err(Refusal::Budget));
    }

    #[test]
    fn nonaffine_siblings_and_unsupported_operators_preserve_source_refusal() {
        use crate::expr::MathFunc;
        let mut m = model();
        let x = m.objective;
        let nonlinear = binary(&mut m, BinOp::Mul, x, x);
        let zero = m.arena.add(ExprNode::Constant(0.0));
        let invalid = binary(&mut m, BinOp::Div, zero, zero);
        let sum = m.arena.add(ExprNode::SumOver {
            terms: vec![nonlinear, invalid],
        });
        let abs = m.arena.add(ExprNode::UnaryOp {
            op: UnOp::Abs,
            operand: invalid,
        });
        let sin = m.arena.add(ExprNode::FunctionCall {
            func: MathFunc::Sin,
            args: vec![invalid],
        });
        let dangling = m.arena.add(ExprNode::FunctionCall {
            func: MathFunc::Sin,
            args: vec![ExprId(usize::MAX)],
        });
        for root in [sum, abs, sin, dangling] {
            let mut ctx = Context::new(&m, None).unwrap();
            assert_eq!(ctx.affine_view(root), Err(Refusal::Source));
        }
    }

    #[test]
    fn constant_rows_report_tautologies_and_contradictions_without_fixing() {
        let mut m = model();
        let constant = m.arena.add(ExprNode::Constant(2.0));
        for (sense, rhs) in [
            (ConstraintSense::Eq, 2.0),
            (ConstraintSense::Eq, 1.0),
            (ConstraintSense::Le, 3.0),
            (ConstraintSense::Le, 1.0),
            (ConstraintSense::Ge, 1.0),
            (ConstraintSense::Ge, 3.0),
        ] {
            m.constraints.push(ConstraintRepr {
                body: constant,
                sense,
                rhs,
                name: None,
            });
        }
        let mut ctx = Context::new(&m, None).unwrap();
        let mut bounds = vec![Interval::new(0.0, 10.0)];
        for row in 0..6 {
            assert_eq!(
                ctx.project(row, &mut bounds).unwrap(),
                Projection {
                    changes: 0,
                    contradiction: row % 2 == 1,
                    constant_row: true,
                }
            );
            assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        }
    }

    #[test]
    fn canonical_nonlinear_graph_uses_maximal_exact_affine_children() {
        let mut m = model();
        let x = m.objective;
        let large = m.arena.add(ExprNode::Constant(9007199254740992.0));
        let shared = binary(&mut m, BinOp::Mul, large, x);
        let first = binary(&mut m, BinOp::Add, shared, x);
        let difference = binary(&mut m, BinOp::Sub, first, shared);
        let zero = binary(&mut m, BinOp::Sub, difference, x);
        let two = m.arena.add(ExprNode::Constant(2.0));
        let base = binary(&mut m, BinOp::Add, two, zero);
        let denominator = binary(&mut m, BinOp::Add, base, x);
        let one = m.arena.add(ExprNode::Constant(1.0));
        m.objective = binary(&mut m, BinOp::Div, one, denominator);
        m.constraints.push(ConstraintRepr {
            body: difference,
            sense: ConstraintSense::Eq,
            rhs: 3.0,
            name: Some("kept equality".into()),
        });
        let literal = m.arena.evaluate(difference, &[3.0]);
        assert_eq!(literal, 4.0);
        let mut ctx = Context::new(&m, None).unwrap();
        let (canonical, mapping) = ctx.canonical_model().unwrap();
        assert_eq!(canonical.constraints.len(), 1);
        assert_eq!(
            canonical.constraints[0].name.as_deref(),
            Some("kept equality")
        );
        assert_eq!(
            canonical
                .arena
                .evaluate(canonical.constraints[0].body, &[3.0]),
            3.0
        );
        assert_eq!(canonical.arena.evaluate(canonical.objective, &[3.0]), 0.2);
        assert_eq!(mapping[first.0], ExprId(usize::MAX));
        assert!(ctx.point_row(0, &[3.0]).unwrap());
        assert!(!ctx.point_row(0, &[2.0]).unwrap());
        assert_eq!(ctx.exact_row_view(0).unwrap(), (3.0, vec![(0, 1.0)]));
        assert_eq!(m.arena.evaluate(difference, &[3.0]), 4.0);
    }

    #[test]
    fn source_snapshot_domains_and_shared_deadline_have_separate_lifetimes() {
        let mut m = model();
        let root = m.objective;
        m.constraints.push(ConstraintRepr {
            body: root,
            sense: ConstraintSense::Le,
            rhs: 4.0,
            name: None,
        });
        let mut context = Context::new(&m, None).unwrap();
        m.constraints[0].rhs = 2.0;
        assert!(context.point_row(0, &[3.0]).unwrap());
        assert!(!Context::new(&m, None)
            .unwrap()
            .point_row(0, &[3.0])
            .unwrap());
        let mut child = vec![Interval::new(0.0, 1.0)];
        context.project(0, &mut child).unwrap();
        let mut parent = vec![Interval::new(0.0, 10.0)];
        context.project(0, &mut parent).unwrap();
        assert_eq!(parent[0].hi, 4.0);
        assert_eq!(context.affine_view(root).unwrap(), (0.0, vec![(0, 1.0)]));
        let used = context.stats().ops;
        context.affine_view(root).unwrap();
        assert!(context.stats().ops > used);
        context.set_deadline(Some(Instant::now()));
        context.set_deadline(None);
        assert_eq!(context.affine_view(root), Err(Refusal::Budget));
        assert_eq!(context.refusal(), Some(Refusal::Budget));
    }

    #[test]
    fn suspended_native_owners_preserve_source_rows_and_original_witness() {
        use crate::presolve as p;
        let mut m = model();
        let x = m.objective;
        let large = m.arena.add(ExprNode::Constant(9007199254740992.0));
        let shared = binary(&mut m, BinOp::Mul, large, x);
        let first = binary(&mut m, BinOp::Add, shared, x);
        let second = binary(&mut m, BinOp::Sub, first, shared);
        let cancelled = binary(&mut m, BinOp::Sub, second, x);
        m.constraints.push(ConstraintRepr {
            body: cancelled,
            sense: ConstraintSense::Eq,
            rhs: 0.0,
            name: Some("original cancellation".into()),
        });
        let original = format!("{:?}", m);
        for transformed in [
            p::eliminate::eliminate_variables(&m).0,
            p::aggregate::aggregate_variables(&m).0,
            p::factorable_elim::factorable_eliminate(&m).0,
            p::redundancy::detect_row_redundancy(&m).0,
            p::coefficient_strengthening::coefficient_strengthening(&m).0,
            p::substitute::substitute_variables(&m).0,
            p::polynomial::reformulate_polynomial(&m).0,
        ] {
            assert_eq!(format!("{:?}", transformed), original);
        }
        assert!(p::cliques::extract_cliques(&m).0.edges.is_empty());
        assert!(p::symmetry::detect_symmetries(&m).0.is_empty());
        assert!(m.arena.quadratic_form(cancelled, 100).is_none());
        assert!(p::obbt::extract_linear_coeffs(&m.arena, cancelled).is_none());
        assert!(p::obbt::extract_linear_rows(&m).is_empty());
        let mut bounds = vec![Interval::new(0.0, 10.0)];
        p::reduction_constraints::detect_reduction_constraints(&m, &mut bounds);
        p::simplify::simplify(&m, &mut bounds);
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        assert_eq!(
            p::probing::probe_binary_vars(&m, &bounds).tightened_bounds[0].hi,
            10.0
        );
        assert_eq!(p::fbbt::fbbt(&m, 10, 0.0).unwrap().bounds[0].hi, 10.0);
        let stats = p::fbbt_fp::fbbt_fixed_point(&m, &mut bounds, Default::default()).unwrap();
        assert!(!stats.infeasible);
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        assert!(Context::new(&m, None)
            .unwrap()
            .point_row(0, &[1.0])
            .unwrap());
    }

    #[test]
    fn projection_budget_refusal_survives_direct_retry_and_malformed_domains_are_atomic() {
        let mut m = model();
        let root = m.objective;
        m.constraints.push(ConstraintRepr {
            body: root,
            sense: ConstraintSense::Le,
            rhs: 1.0,
            name: None,
        });
        let mut ctx = Context::new(&m, None).unwrap();
        ctx.affine_view(root).unwrap();
        let mut bad_box = vec![Interval::new(2.0, 1.0)];
        assert_eq!(ctx.project(0, &mut bad_box), Err(Refusal::Source));
        assert_eq!((bad_box[0].lo, bad_box[0].hi), (2.0, 1.0));
        assert_eq!(ctx.refusal(), None);
        let mut bounds = vec![Interval::new(0.0, 10.0)];
        ctx.work.ops = 999_999;
        assert_eq!(ctx.project(0, &mut bounds), Err(Refusal::Budget));
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        assert_eq!(ctx.affine_view(root), Err(Refusal::Budget));
        assert_eq!(ctx.refusal(), Some(Refusal::Budget));
        assert_eq!(ctx.refuse(Refusal::Source), Refusal::Budget);
    }

    #[test]
    fn initial_capture_allowance_is_checked_before_native_admission() {
        let m = model();
        assert_eq!(
            Context::new_with_capture(&m, None, 1_000_001, 0, 0).err(),
            Some(Refusal::Budget)
        );
        assert_eq!(
            Context::new_with_capture(&m, None, 0, 0, 32 * 1024 * 1024).err(),
            Some(Refusal::Budget)
        );
        let context = Context::new_with_capture(&m, None, 7, 11, 1024).unwrap();
        assert!(context.stats().ops >= 7);
        assert!(context.stats().edges >= 11);
        assert!(context.stats().payload >= 1024);
    }

    #[test]
    fn malformed_function_arity_refuses_before_numerical_or_row_authority() {
        for (function, arity) in [
            (MathFunc::Sin, 0),
            (MathFunc::Centropy, 1),
            (MathFunc::Min, 0),
            (MathFunc::NormP(0), 1),
        ] {
            let mut model = model();
            let zero = model.arena.add(ExprNode::Constant(0.0));
            let invalid = model.arena.add(ExprNode::FunctionCall {
                func: function,
                args: vec![zero; arity],
            });
            model.objective = invalid;
            assert_eq!(Context::new(&model, None).err(), Some(Refusal::Source));
        }
    }
    #[test]
    fn canonical_large_name_copies_refuse_before_exceeding_cumulative_payload() {
        let mut source = model();
        let name = "n".repeat(10 * 1024 * 1024);
        source.variables[0].name = name.clone();
        let ExprNode::Variable {
            name: node_name, ..
        } = source.arena.get(source.objective)
        else {
            unreachable!()
        };
        assert_eq!(node_name, "x");
        // A second large variable leaf is a separate source allocation.
        source.objective = source.arena.add(ExprNode::Variable {
            name,
            index: 0,
            size: 1,
            shape: vec![],
        });
        let mut context = Context::new(&source, None).unwrap();
        let admitted = context.stats().payload;
        assert!(admitted >= 20 * 1024 * 1024);
        assert_eq!(context.canonical_model().err(), Some(Refusal::Budget));
        assert_eq!(context.refusal(), Some(Refusal::Budget));
        assert!(context.stats().payload <= 32 * 1024 * 1024);
        assert!(context.stats().payload < admitted + 20 * 1024 * 1024);

        // Repeated successful exports spend the same allowance, including the
        // additional VarInfo name copied into every new canonical variable.
        let mut small = model();
        small.variables[0].name = "v".repeat(1024 * 1024);
        let mut context = Context::new(&small, None).unwrap();
        let mut successes = 0;
        loop {
            let before = context.stats().payload;
            match context.canonical_model() {
                Ok((canonical, _)) => {
                    successes += 1;
                    assert_eq!(canonical.variables[0].name.len(), 1024 * 1024);
                    assert!(context.stats().payload >= before + 2 * 1024 * 1024);
                }
                Err(error) => {
                    assert_eq!(error, Refusal::Budget);
                    break;
                }
            }
            assert!(successes < 32);
        }
        assert!(successes > 1);
        assert!(context.stats().payload <= 32 * 1024 * 1024);
        assert_eq!(context.reserve_source_copy(), Err(Refusal::Budget));
    }

    #[test]
    fn interval_copy_reservation_is_atomic_and_counts_empty_invocations() {
        let mut context = Context::new(&model(), None).unwrap();
        let before = context.stats();
        context.reserve_intervals(3, 2).unwrap();
        assert_eq!(
            context.stats().payload - before.payload,
            6 * std::mem::size_of::<Interval>()
        );
        assert!(context.stats().ops > before.ops);
        let before = context.stats();
        context.reserve_intervals(0, 1).unwrap();
        assert_eq!(context.stats().payload, before.payload);
        assert_eq!(context.stats().ops, before.ops + 1);
        let before = context.stats();
        assert_eq!(
            context.reserve_intervals(usize::MAX, 2),
            Err(Refusal::Budget)
        );
        assert_eq!(context.stats().payload, before.payload);
        assert_eq!(context.refusal(), Some(Refusal::Budget));
    }
    fn checked_call(model: &mut ModelRepr, func: MathFunc, args: Vec<ExprId>) -> ExprId {
        model.arena.add(ExprNode::FunctionCall { func, args })
    }

    #[test]
    fn checked_point_rejects_undefined_children_hidden_by_total_parents() {
        let mut source = model();
        let x = source.objective;
        let minus_one = source.arena.add(ExprNode::Constant(-1.0));
        let zero = source.arena.add(ExprNode::Constant(0.0));
        let log = checked_call(&mut source, MathFunc::Log, vec![minus_one]);
        let sign = checked_call(&mut source, MathFunc::Sign, vec![log]);
        let sqrt = checked_call(&mut source, MathFunc::Sqrt, vec![minus_one]);
        let max = checked_call(&mut source, MathFunc::Max, vec![zero, zero, sqrt]);
        let masked_product = binary(&mut source, BinOp::Mul, zero, log);
        source.objective = sign;
        let mut context = Context::new(&source, None).unwrap();
        for root in [sign, max, masked_product] {
            assert_eq!(context.checked_value(root, &[1.0]).unwrap(), None);
            assert_eq!(context.refusal(), None);
        }
        assert_eq!(context.checked_value(x, &[1.0]).unwrap(), Some(1.0));

        let mut source = model();
        let x = source.objective;
        let one = source.arena.add(ExprNode::Constant(1.0));
        let zero = source.arena.add(ExprNode::Constant(0.0));
        let reciprocal = binary(&mut source, BinOp::Div, one, x);
        let power = binary(&mut source, BinOp::Pow, reciprocal, zero);
        let affine_zero_power = binary(&mut source, BinOp::Pow, x, zero);
        source.objective = power;
        let mut context = Context::new(&source, None).unwrap();
        assert_eq!(context.checked_value(power, &[0.0]).unwrap(), None);
        // A nonaffine base has no qualified nonzero proof for exponent zero.
        assert_eq!(context.checked_value(power, &[1.0]).unwrap(), None);
        assert_eq!(
            context.checked_value(affine_zero_power, &[0.0]).unwrap(),
            None
        );
        assert_eq!(
            context.checked_value(affine_zero_power, &[1.0]).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            context.checked_value(reciprocal, &[2.0]).unwrap(),
            Some(0.5)
        );
        assert_eq!(context.checked_value(power, &[0.0]).unwrap(), None);
        assert_eq!(context.refusal(), None);
    }

    #[test]
    fn checked_point_uses_exact_affine_partial_domain_operands() {
        let mut source = model();
        let x = source.objective;
        let y = source.arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        source.variables.push(VarInfo {
            name: "y".into(),
            var_type: VarType::Continuous,
            offset: 1,
            size: 1,
            shape: vec![],
            lb: vec![0.0],
            ub: vec![10.0],
        });
        source.n_vars = 2;
        let one = source.arena.add(ExprNode::Constant(1.0));
        let sum = binary(&mut source, BinOp::Add, x, y);
        let argument = binary(&mut source, BinOp::Sub, sum, one);
        let sqrt = checked_call(&mut source, MathFunc::Sqrt, vec![argument]);
        source.objective = sqrt;
        let tiny = 2.0f64.powi(-54);
        // The raw diagnostic rounds both signed arguments to zero.
        assert_eq!(source.arena.evaluate(argument, &[-tiny, 1.0]), 0.0);
        assert_eq!(source.arena.evaluate(argument, &[tiny, 1.0]), 0.0);
        let mut context = Context::new(&source, None).unwrap();
        assert_eq!(context.checked_value(sqrt, &[-tiny, 1.0]).unwrap(), None);
        assert_eq!(
            context.checked_value(sqrt, &[tiny, 1.0]).unwrap(),
            Some(2.0f64.powi(-27))
        );
        assert_eq!(context.checked_value(sqrt, &[0.0, 1.0]).unwrap(), Some(0.0));
        assert_eq!(context.refusal(), None);
    }

    #[test]
    fn checked_point_preserves_affine_cancellation_and_all_nary_arguments() {
        let mut source = model();
        let x = source.objective;
        let large = source.arena.add(ExprNode::Constant(9007199254740992.0));
        let product = binary(&mut source, BinOp::Mul, large, x);
        let plus = binary(&mut source, BinOp::Add, product, x);
        let cancellation = binary(&mut source, BinOp::Sub, plus, product);
        let one = source.arena.add(ExprNode::Constant(1.0));
        let two = source.arena.add(ExprNode::Constant(2.0));
        let max = checked_call(&mut source, MathFunc::Max, vec![x, one, two]);
        let min = checked_call(&mut source, MathFunc::Min, vec![x, two, one]);
        source.objective = cancellation;
        let mut context = Context::new(&source, None).unwrap();
        // Internal exact values 3*2^53+3 need not export to binary64.
        assert_eq!(
            context.checked_value(cancellation, &[3.0]).unwrap(),
            Some(3.0)
        );
        assert_eq!(context.checked_value(max, &[0.0]).unwrap(), Some(2.0));
        assert_eq!(context.checked_value(min, &[3.0]).unwrap(), Some(1.0));
        assert_eq!(context.refusal(), None);
    }

    #[test]
    fn checked_point_partial_domains_require_qualified_affine_operands() {
        let mut source = model();
        let x = source.objective;
        let square = binary(&mut source, BinOp::Mul, x, x);
        let sqrt = checked_call(&mut source, MathFunc::Sqrt, vec![square]);
        let exp = checked_call(&mut source, MathFunc::Exp, vec![x]);
        let log_exp = checked_call(&mut source, MathFunc::Log, vec![exp]);
        let tan = checked_call(&mut source, MathFunc::Tan, vec![x]);
        let sin = checked_call(&mut source, MathFunc::Sin, vec![x]);
        let total = checked_call(&mut source, MathFunc::Exp, vec![sin]);
        let one = source.arena.add(ExprNode::Constant(1.0));
        let reciprocal_square = binary(&mut source, BinOp::Div, one, square);
        source.objective = total;
        let mut context = Context::new(&source, None).unwrap();
        for root in [sqrt, log_exp, tan, reciprocal_square] {
            assert_eq!(context.checked_value(root, &[1.0]).unwrap(), None);
        }
        assert_eq!(context.checked_value(total, &[0.0]).unwrap(), Some(1.0));
        assert_eq!(context.refusal(), None);
    }

    #[test]
    fn checked_point_strict_unary_domains_and_integer_power_controls() {
        for (function, invalid, valid) in [
            (MathFunc::Log, 0.0, 1.0),
            (MathFunc::Log2, -1.0, 1.0),
            (MathFunc::Log10, 0.0, 1.0),
            (MathFunc::Sqrt, -1.0, 0.0),
            (MathFunc::Log1p, -1.0, 0.0),
            (MathFunc::Asin, 1.5, 1.0),
            (MathFunc::Acos, -1.5, -1.0),
            (MathFunc::Acosh, 0.5, 1.0),
            (MathFunc::Atanh, 1.0, 0.0),
            (MathFunc::Entropy, -1.0, 0.0),
        ] {
            let mut source = model();
            let x = source.objective;
            let root = checked_call(&mut source, function, vec![x]);
            source.objective = root;
            let mut context = Context::new(&source, None).unwrap();
            assert_eq!(context.checked_value(root, &[invalid]).unwrap(), None);
            assert!(context
                .checked_value(root, &[valid])
                .unwrap()
                .unwrap()
                .is_finite());
            assert_eq!(context.refusal(), None);
        }
        for (exponent, invalid, valid, expected) in [(-1.0, 0.0, 2.0, 0.5), (0.5, -1.0, 4.0, 2.0)] {
            let mut source = model();
            let x = source.objective;
            let exponent = source.arena.add(ExprNode::Constant(exponent));
            let root = binary(&mut source, BinOp::Pow, x, exponent);
            source.objective = root;
            let mut context = Context::new(&source, None).unwrap();
            assert_eq!(context.checked_value(root, &[invalid]).unwrap(), None);
            assert_eq!(
                context.checked_value(root, &[valid]).unwrap(),
                Some(expected)
            );
        }
    }

    #[test]
    fn checked_point_retains_reciprocal_search_and_charges_each_candidate() {
        let mut source = model();
        let x = source.objective;
        let six = source.arena.add(ExprNode::Constant(6000.0));
        let twelve = source.arena.add(ExprNode::Constant(12000.0));
        let a = binary(&mut source, BinOp::Div, six, x);
        let b = binary(&mut source, BinOp::Div, twelve, x);
        let root = binary(&mut source, BinOp::Add, a, b);
        source.objective = root;
        let mut context = Context::new(&source, None).unwrap();
        let before = context.stats();
        assert_eq!(context.checked_value(root, &[3.0]).unwrap(), Some(6000.0));
        let first = context.stats();
        assert!(first.ops > before.ops && first.payload > before.payload);
        assert_eq!(context.checked_value(root, &[0.0]).unwrap(), None);
        assert_eq!(context.checked_value(root, &[6.0]).unwrap(), Some(3000.0));
        assert!(context.stats().ops > first.ops && context.stats().payload > first.payload);
        assert_eq!(context.source().objective, root);
        assert!(matches!(
            context.source().arena.get(root),
            ExprNode::BinaryOp { op: BinOp::Add, .. }
        ));
    }

    #[test]
    fn checked_point_stronger_refusals_are_sticky_and_scratch_is_precharged() {
        let mut source = model();
        let x = source.objective;
        let root = checked_call(&mut source, MathFunc::Exp, vec![x]);
        source.objective = root;
        let mut arithmetic = Context::new(&source, None).unwrap();
        assert_eq!(
            arithmetic.checked_value(root, &[1.0e100]),
            Err(Refusal::Arithmetic)
        );
        assert_eq!(
            arithmetic.checked_value(root, &[0.0]),
            Err(Refusal::Arithmetic)
        );
        let mut budget = Context::new(&source, None).unwrap();
        let remaining = 32 * 1024 * 1024 - budget.stats().payload;
        budget.charge_capture(0, 0, remaining - 1).unwrap();
        let before = budget.stats().payload;
        assert_eq!(budget.checked_value(root, &[0.0]), Err(Refusal::Budget));
        assert_eq!(budget.stats().payload, before);
        assert_eq!(budget.checked_value(root, &[0.0]), Err(Refusal::Budget));
        let mut deadline = Context::new(&source, None).unwrap();
        deadline.set_deadline(Some(Instant::now()));
        assert_eq!(deadline.checked_value(root, &[0.0]), Err(Refusal::Budget));
        let mut source = model();
        let large = source.arena.add(ExprNode::Constant(9007199254740992.0));
        let one = source.arena.add(ExprNode::Constant(1.0));
        let sum = binary(&mut source, BinOp::Add, large, one);
        let root = checked_call(&mut source, MathFunc::Sin, vec![sum]);
        source.objective = root;
        let mut export = Context::new(&source, None).unwrap();
        assert_eq!(export.checked_value(root, &[0.0]), Err(Refusal::Export));
        assert_eq!(export.checked_value(root, &[0.0]), Err(Refusal::Export));
    }
}
