//! Complete three-label elimination under the original exact source owner.
use super::*;
use crate::expr::{ObjectiveSense, VarType};
mod proof;
pub use proof::{LabelPreflight, LabelRootProof};

#[derive(Clone, Copy)]
struct Term {
    coefficient: Rational,
    columns: [usize; 2],
    degree: usize,
}

/// Diagnostic of an admitted original source, never a root proof.
#[derive(Debug)]
pub struct LabelInventory {
    /// Actual original scalar columns, in original row/member order.
    pub groups: Vec<[usize; 3]>,
    /// Exact original nonzero equality-block count.
    pub edges: usize,
    /// Original-coordinate deterministic min-fill order.
    pub order: Vec<usize>,
    /// Sorted original group separators; no numeric DP values.
    pub separators: Vec<Vec<usize>>,
    /// Complete quotient table sizes, computed without pattern allocation.
    pub states: Vec<usize>,
    /// Native sizes used by this inventory, not an allocation/RSS claim.
    pub layout: [usize; 4],
    weights: Vec<Rational>,
}

impl Context {
    /// Inventory the exact admitted source and fixed plan under this owner.
    /// This is not a proof and grants no result or numerical-fallback authority.
    pub fn label_inventory(&mut self) -> Result<Option<LabelInventory>> {
        let result = self.label_inventory_inner();
        self.retain(result)
    }

    fn label_inventory_inner(&mut self) -> Result<Option<LabelInventory>> {
        self.poll()?;
        let source = Arc::clone(&self.model);
        // Admission already inspected every original root and all children.
        // This collector additionally visits every objective child before any
        // unsupported-node decision or zero/cancellation simplification.
        let nodes = source.arena.len();
        let mut source_edges = 0usize;
        for index in 0..nodes {
            self.work.charge(1, 0)?;
            source_edges += match source.arena.get(ExprId(index)) {
                ExprNode::BinaryOp { .. } => 2,
                ExprNode::UnaryOp { .. } => 1,
                ExprNode::FunctionCall { args, .. } => args.len(),
                ExprNode::SumOver { terms } => terms.len(),
                _ => 0,
            };
        }
        // Every pending push is a root or one original child edge. Pre-size
        // once instead of estimating cumulative geometric Vec growth.
        let stack_capacity = nodes + source_edges + 1;
        self.work.reserve_payload(
            nodes + 1,
            nodes * (std::mem::size_of::<Option<Vec<Term>>>() + 1)
                + stack_capacity * std::mem::size_of::<(ExprId, bool)>(),
        )?;
        let mut memo: Vec<Option<Vec<Term>>> = vec![None; nodes];
        let mut unsupported = vec![false; nodes];
        let mut stack = Vec::with_capacity(stack_capacity);
        self.work.poll()?;
        stack.push((source.objective, false));
        while let Some((id, done)) = stack.pop() {
            self.work.charge(1, 0)?;
            if memo[id.0].is_some() || unsupported[id.0] {
                continue;
            }
            let children = self.children(id)?;
            if !done {
                if children.len() > 65_536 - self.work.edges {
                    return Err(Refusal::Budget);
                }
                self.work.edges += children.len();
                self.work.charge(children.len() + 1, 0)?;
                stack.push((id, true));
                stack.extend(children.iter().rev().map(|&c| (c, false)));
                continue;
            }
            if children.iter().any(|c| unsupported[c.0]) {
                unsupported[id.0] = true;
                continue;
            }
            let term = |coefficient, columns, degree| Term {
                coefficient,
                columns,
                degree,
            };
            let out = match source.arena.get(id) {
                ExprNode::Constant(x) => {
                    self.work.charge(1, 1)?;
                    vec![term(Rational::from_f64(*x)?, [0, 0], 0)]
                }
                ExprNode::Variable { index, .. } => {
                    self.work.charge(1, 1)?;
                    vec![term(Rational::ONE, [source.variables[*index].offset, 0], 1)]
                }
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => {
                    let a = memo[operand.0].as_ref().ok_or(Refusal::Source)?;
                    self.work.charge(a.len(), a.len())?;
                    let mut out = Vec::with_capacity(a.len());
                    for t in a {
                        out.push(term(
                            t.coefficient.neg(&mut self.work)?,
                            t.columns,
                            t.degree,
                        ));
                    }
                    out
                }
                ExprNode::BinaryOp {
                    op: BinOp::Add | BinOp::Sub,
                    left,
                    right,
                } => {
                    let a = memo[left.0].as_ref().ok_or(Refusal::Source)?;
                    let b = memo[right.0].as_ref().ok_or(Refusal::Source)?;
                    self.work.charge(a.len() + b.len(), a.len() + b.len())?;
                    let mut out = Vec::with_capacity(a.len() + b.len());
                    out.extend_from_slice(a);
                    let subtract = matches!(
                        source.arena.get(id),
                        ExprNode::BinaryOp { op: BinOp::Sub, .. }
                    );
                    for t in b {
                        out.push(term(
                            if subtract {
                                t.coefficient.neg(&mut self.work)?
                            } else {
                                t.coefficient
                            },
                            t.columns,
                            t.degree,
                        ));
                    }
                    out
                }
                ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left,
                    right,
                } => {
                    let a = memo[left.0].as_ref().ok_or(Refusal::Source)?;
                    let b = memo[right.0].as_ref().ok_or(Refusal::Source)?;
                    let count = a.len().checked_mul(b.len()).ok_or(Refusal::Budget)?;
                    self.work.charge(count, count)?;
                    let mut out = Vec::with_capacity(count);
                    let mut declined = false;
                    for x in a {
                        for y in b {
                            self.work.charge(1, 0)?;
                            if x.degree + y.degree > 2 {
                                declined = true;
                                continue;
                            }
                            let mut cols = [0; 2];
                            cols[..x.degree].copy_from_slice(&x.columns[..x.degree]);
                            cols[x.degree..x.degree + y.degree]
                                .copy_from_slice(&y.columns[..y.degree]);
                            if x.degree + y.degree == 2 {
                                cols.sort_unstable();
                                if cols[0] == cols[1] {
                                    declined = true;
                                    continue;
                                }
                            }
                            out.push(term(
                                x.coefficient.mul(y.coefficient, &mut self.work)?,
                                cols,
                                x.degree + y.degree,
                            ));
                        }
                    }
                    if declined {
                        unsupported[id.0] = true;
                        continue;
                    }
                    out
                }
                ExprNode::SumOver { terms } => {
                    let count = terms.iter().try_fold(0usize, |n, c| {
                        n.checked_add(memo[c.0].as_ref().ok_or(Refusal::Source)?.len())
                            .ok_or(Refusal::Budget)
                    })?;
                    self.work.charge(count, count)?;
                    let mut out = Vec::with_capacity(count);
                    for c in terms {
                        out.extend_from_slice(memo[c.0].as_ref().ok_or(Refusal::Source)?);
                    }
                    out
                }
                _ => {
                    unsupported[id.0] = true;
                    continue;
                }
            };
            // Coefficient entry envelopes include these flat buffers. We do not
            // discard zero terms before the full grammar has been inspected.
            self.work.charge(out.len(), 0)?;
            memo[id.0] = Some(out);
        }
        if unsupported[source.objective.0] {
            return Ok(None);
        }
        if source.objective_sense != ObjectiveSense::Minimize
            || source.n_vars != 3 * source.constraints.len()
            || source.variables.iter().any(|v| {
                !matches!(v.var_type, VarType::Integer | VarType::Binary)
                    || v.lb != [0.0]
                    || v.ub != [1.0]
            })
        {
            return Ok(None);
        }
        let n = source.n_vars;
        let g = source.constraints.len();
        let cells = n.checked_mul(n).ok_or(Refusal::Budget)?;
        self.work.charge(cells + n + g, cells + n)?;
        self.work.reserve_payload(
            n + g,
            n * std::mem::size_of::<usize>() + g * std::mem::size_of::<[usize; 3]>(),
        )?;
        let mut pairs = vec![Rational::ZERO; cells];
        let mut unary = vec![Rational::ZERO; n];
        let mut offset = Rational::ZERO;
        for t in memo[source.objective.0].as_ref().ok_or(Refusal::Source)? {
            let slot = match t.degree {
                0 => &mut offset,
                1 => &mut unary[t.columns[0]],
                2 => &mut pairs[t.columns[0] * n + t.columns[1]],
                _ => return Err(Refusal::Source),
            };
            *slot = slot.add(t.coefficient, &mut self.work)?;
        }
        if offset != Rational::ZERO || unary.iter().any(|&x| x != Rational::ZERO) {
            return Ok(None);
        }
        let mut groups = Vec::with_capacity(g);
        let mut owner = vec![usize::MAX; n];
        for (i, row) in source.constraints.iter().enumerate() {
            self.work.charge(1, 0)?;
            let form = self.extract(row.body)?;
            if row.sense != ConstraintSense::Eq
                || form.terms.len() != 3
                || Rational::from_f64(row.rhs)?
                    != Rational::ONE.add(form.constant, &mut self.work)?
                || form.terms.iter().any(|&(_, v)| v != Rational::ONE)
            {
                return Ok(None);
            }
            let mut group = [0; 3];
            for (k, &(j, _)) in form.terms.iter().enumerate() {
                if owner[j] != usize::MAX {
                    return Ok(None);
                }
                owner[j] = i;
                group[k] = j;
            }
            groups.push(group);
        }
        if owner.contains(&usize::MAX) {
            return Ok(None);
        }
        self.work.charge(g * g, g * g)?;
        let mut weights = vec![Rational::ZERO; g * g];
        self.work.reserve_payload(g * g + g + 1, g * g + g + 1)?;
        let mut graph = vec![false; g * g];
        let mut edges = 0;
        for a in 0..g {
            for b in a + 1..g {
                let coefficient = |j: usize, k: usize| pairs[j.min(k) * n + j.max(k)];
                let w = coefficient(groups[a][0], groups[b][0]);
                for c in 0..3 {
                    for d in 0..3 {
                        self.work.charge(1, 0)?;
                        if coefficient(groups[a][c], groups[b][d])
                            != if c == d { w } else { Rational::ZERO }
                        {
                            return Ok(None);
                        }
                    }
                }
                weights[a * g + b] = w;
                weights[b * g + a] = w;
                if w != Rational::ZERO {
                    graph[a * g + b] = true;
                    graph[b * g + a] = true;
                    edges += 1;
                }
            }
        }
        // Cross-colour products within one original group are identically zero
        // on the admitted domain. They have still been fully visited/collected.
        self.work.reserve_payload(
            3 * g + 1,
            g * (2 * std::mem::size_of::<usize>() + std::mem::size_of::<Vec<usize>>()) + g,
        )?;
        let mut alive = vec![true; g];
        let mut order = Vec::with_capacity(g);
        let mut separators = Vec::with_capacity(g);
        let mut states = Vec::with_capacity(g);
        for _ in 0..g {
            let mut best = None;
            for a in 0..g {
                if alive[a] {
                    let mut degree = 0;
                    let mut missing = 0;
                    for b in 0..g {
                        self.work.charge(1, 0)?;
                        if !alive[b] || !graph[a * g + b] {
                            continue;
                        }
                        degree += 1;
                        for c in b + 1..g {
                            self.work.charge(1, 0)?;
                            if alive[c] && graph[a * g + c] && !graph[b * g + c] {
                                missing += 1;
                            }
                        }
                    }
                    let score = (missing, degree, a);
                    if best.is_none_or(|old| score < old) {
                        best = Some(score);
                    }
                }
            }
            let (_, degree, a) = best.ok_or(Refusal::Source)?;
            self.work
                .reserve_payload(g, degree * std::mem::size_of::<usize>())?;
            let mut sep = Vec::with_capacity(degree);
            self.work.poll()?;
            for b in 0..g {
                if alive[b] && graph[a * g + b] {
                    sep.push(b);
                }
            }
            self.work.poll()?;
            for &b in &sep {
                for &c in &sep {
                    self.work.charge(1, 0)?;
                    if b != c {
                        graph[b * g + c] = true;
                    }
                }
            }
            let mut counts = [1usize, 0, 0, 0];
            for _ in 0..sep.len() {
                self.work.charge(3, 0)?;
                counts = [
                    0,
                    counts[1].checked_add(counts[0]).ok_or(Refusal::Budget)?,
                    counts[2]
                        .checked_mul(2)
                        .and_then(|n| n.checked_add(counts[1]))
                        .ok_or(Refusal::Budget)?,
                    counts[3]
                        .checked_mul(3)
                        .and_then(|n| n.checked_add(counts[2]))
                        .ok_or(Refusal::Budget)?,
                ];
            }
            states.push(
                counts
                    .iter()
                    .try_fold(0usize, |a, b| a.checked_add(*b).ok_or(Refusal::Budget))?,
            );
            alive[a] = false;
            order.push(a);
            separators.push(sep);
        }
        self.poll()?;
        Ok(Some(LabelInventory {
            groups,
            edges,
            order,
            separators,
            states,
            weights,
            layout: [
                std::mem::size_of::<Rational>(),
                std::mem::size_of::<Term>(),
                std::mem::size_of::<ExprNode>(),
                std::mem::size_of::<Form>(),
            ],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ModelBuilder, VarType};

    fn two_groups() -> ModelRepr {
        let mut b = ModelBuilder::new();
        for j in 0..6 {
            b.add_variable(
                format!("x{j}"),
                VarType::Integer,
                vec![],
                vec![0.0],
                vec![1.0],
            );
        }
        let x = b.var_expr_ids.clone();
        for chunk in x.chunks(3) {
            let row = b.arena.add(ExprNode::SumOver {
                terms: chunk.to_vec(),
            });
            b.constraints.push(ConstraintRepr {
                body: row,
                sense: ConstraintSense::Eq,
                rhs: 1.0,
                name: None,
            });
        }
        let mut products = Vec::new();
        for c in 0..3 {
            products.push(b.arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: x[c],
                right: x[c + 3],
            }));
        }
        let objective = b.arena.add(ExprNode::SumOver { terms: products });
        b.objective = Some(objective);
        b.objective_sense = ObjectiveSense::Minimize;
        b.build()
    }

    #[test]
    fn inventory_uses_original_groups_without_numeric_tables() {
        let source = two_groups();
        let mut c = Context::new(&source, None).unwrap();
        assert_eq!(
            c.affine_view(source.objective).unwrap_err(),
            Refusal::NotAffine
        );
        assert_eq!(c.diagonal_view().unwrap_err(), Refusal::NotAffine);
        let before = c.stats();
        let inventory = c.label_inventory().unwrap().unwrap();
        assert_eq!(inventory.groups, [[0, 1, 2], [3, 4, 5]]);
        assert_eq!(inventory.edges, 1);
        assert_eq!(inventory.order, [0, 1]);
        assert_eq!(inventory.separators, [vec![1], vec![]]);
        assert_eq!(inventory.states, [1, 1]);
        assert!(c.stats().ops > before.ops && c.stats().payload > before.payload);
        assert_eq!(c.refusal(), None);
    }

    #[test]
    fn inventory_declines_domain_row_and_colour_mismatch() {
        let source = two_groups();
        let mut cases = Vec::new();
        let mut domain = source.clone();
        domain.variables[0].var_type = VarType::Continuous;
        cases.push(domain);
        let mut endpoint = source.clone();
        endpoint.constraints[0].rhs = 2.0;
        cases.push(endpoint);
        let mut extra = source.clone();
        extra.constraints.push(extra.constraints[0].clone());
        cases.push(extra);
        let mut colour = source.clone();
        let zero = colour.arena.add(ExprNode::Constant(0.0));
        colour.objective = colour.arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: source.objective,
            right: zero,
        });
        // Inspect a literal square even under an annihilating zero.
        let square = colour.arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: ExprId(0),
            right: ExprId(0),
        });
        colour.objective = colour.arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: square,
            right: zero,
        });
        cases.push(colour);
        for model in cases {
            let mut c = Context::new(&model, None).unwrap();
            assert!(c.label_inventory().unwrap().is_none());
            assert_eq!(c.refusal(), None);
        }
    }

    #[test]
    fn inventory_budget_is_sticky_and_never_refunded() {
        let source = two_groups();
        let mut c = Context::new(&source, None).unwrap();
        c.work.ops = 999_999;
        assert!(matches!(c.label_inventory(), Err(Refusal::Budget)));
        let after = c.stats();
        assert!(matches!(c.label_inventory(), Err(Refusal::Budget)));
        assert_eq!(
            (c.stats().ops, c.stats().entries, c.stats().payload),
            (after.ops, after.entries, after.payload)
        );
        c.set_deadline(None);
        assert_eq!(c.poll(), Err(Refusal::Budget));
    }
}
