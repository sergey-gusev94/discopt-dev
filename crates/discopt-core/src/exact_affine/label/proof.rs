use super::*;

/// Complete checked minimum and original attainer. Only this module can mint it.
/// The Arc pins the exact detached source identity; the binding pins its Python owner.
pub struct LabelRootProof {
    source: Arc<ModelRepr>,
    point: Vec<f64>,
    value: Rational,
}

impl LabelRootProof {
    /// Copy out only under the originating live owner. Each export is charged.
    pub fn export(&self, context: &mut Context) -> Result<(f64, Vec<f64>)> {
        let result = (|| {
            self.check_owner(context)?;
            context
                .work
                .charge(self.point.len() + 1, self.point.len() + 1)?;
            context
                .work
                .reserve_payload(1, self.point.len() * std::mem::size_of::<f64>())?;
            let value = self.value.export()?;
            let point = self.point.clone();
            context.poll()?;
            Ok((value, point))
        })();
        context.retain(result)
    }

    /// Exact values and original coordinate order, never a tolerance test.
    pub fn validate(&self, context: &mut Context, point: &[f64], value: f64) -> Result<()> {
        let result = (|| {
            self.check_owner(context)?;
            context.work.charge(point.len() + 1, 0)?;
            if point.len() != self.point.len()
                || point
                    .iter()
                    .zip(&self.point)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                || !value.is_finite()
                || value.to_bits() != self.value.export()?.to_bits()
            {
                return Err(Refusal::Source);
            }
            context.poll()
        })();
        context.retain(result)
    }

    fn check_owner(&self, context: &Context) -> Result<()> {
        context.poll()?;
        if !Arc::ptr_eq(&self.source, &context.model) {
            return Err(Refusal::Source);
        }
        Ok(())
    }
}

/// Numeric inventory only. Local margin is not integrated publication approval.
#[derive(Debug)]
pub struct LabelPreflight {
    /// Original exactly-one groups.
    pub groups: usize,
    /// Sum of all quotient message cardinalities.
    pub states: usize,
    /// Largest fixed-order separator.
    pub max_separator: usize,
    /// Conservative remaining native operation bound.
    pub operations: usize,
    /// Reserved remaining native entries.
    pub entries: usize,
    /// Additional explicit fixed-capacity bytes.
    pub explicit_bytes: usize,
    /// Fits with the local margin; no integrated publication qualification.
    pub fits_native_with_local_margin: bool,
}

struct NumericPlan {
    counts: Vec<[usize; 4]>,
    parent: Vec<usize>,
    ops: usize,
    entries: usize,
    bytes: usize,
    edge_visits: usize,
    fits: bool,
}

struct Message {
    minimum: Vec<Rational>,
    choice: Vec<u8>,
}

// Complete suffix cardinalities for restricted growth strings with <=3 blocks.
// No labelled 3^width enumeration, hashing, or caller-provided state table.
fn completions(width: usize, work: &mut Work) -> Result<Vec<[usize; 4]>> {
    work.reserve_payload(width + 1, (width + 1) * std::mem::size_of::<[usize; 4]>())?;
    let mut out = vec![[1; 4]; width + 1];
    for r in 1..=width {
        for b in 0..=3 {
            work.charge(1, 0)?;
            out[r][b] = b
                .checked_mul(out[r - 1][b])
                .and_then(|n| n.checked_add(if b < 3 { out[r - 1][b + 1] } else { 0 }))
                .ok_or(Refusal::Budget)?;
        }
    }
    Ok(out)
}

fn pattern(
    mut rank: usize,
    scope: &[usize],
    labels: &mut [u8],
    counts: &[[usize; 4]],
    work: &mut Work,
) -> Result<usize> {
    let mut blocks = 0;
    for (j, &v) in scope.iter().enumerate() {
        let mut found = false;
        for c in 0..(blocks + 1).min(3) {
            work.charge(1, 0)?;
            let next = blocks.max(c + 1);
            let n = counts[scope.len() - j - 1][next];
            if rank < n {
                labels[v] = c as u8;
                blocks = next;
                found = true;
                break;
            }
            rank -= n;
        }
        if !found {
            return Err(Refusal::Source);
        }
    }
    if rank != 0 {
        return Err(Refusal::Source);
    }
    Ok(blocks)
}

fn project(
    scope: &[usize],
    labels: &[u8],
    counts: &[[usize; 4]],
    work: &mut Work,
) -> Result<(usize, [u8; 3], usize)> {
    let mut map = [u8::MAX; 3];
    let mut blocks = 0;
    let mut rank = 0usize;
    for (j, &v) in scope.iter().enumerate() {
        work.charge(1, 0)?;
        let c = *labels.get(v).ok_or(Refusal::Source)? as usize;
        if c >= 3 {
            return Err(Refusal::Source);
        }
        let old = blocks;
        if map[c] == u8::MAX {
            map[c] = blocks as u8;
            blocks += 1;
        }
        let digit = map[c] as usize;
        rank = rank
            .checked_add(
                digit
                    .checked_mul(counts[scope.len() - j - 1][old])
                    .ok_or(Refusal::Budget)?,
            )
            .ok_or(Refusal::Budget)?;
    }
    Ok((rank, map, blocks))
}

impl Context {
    /// Complete fixed-order quotient elimination, original witness checking and
    /// strict scalar delivery. No partial state can produce this private type.
    pub fn label_root_proof(&mut self) -> Result<Option<LabelRootProof>> {
        let result = self.label_root_inner();
        self.retain(result)
    }

    /// Fixed full native numeric plan, with no DP/minimum/choice storage.
    pub fn label_preflight(&mut self) -> Result<Option<LabelPreflight>> {
        let result = (|| {
            let Some(plan) = self.label_inventory_inner()? else {
                return Ok(None);
            };
            let p = self.label_numeric_plan(&plan)?;
            self.poll()?;
            Ok(Some(LabelPreflight {
                groups: plan.groups.len(),
                states: plan.states.iter().sum(),
                max_separator: plan.separators.iter().map(Vec::len).max().unwrap_or(0),
                operations: p.ops,
                entries: p.entries,
                explicit_bytes: p.bytes,
                fits_native_with_local_margin: p.fits,
            }))
        })();
        self.retain(result)
    }

    fn label_numeric_plan(&mut self, plan: &LabelInventory) -> Result<NumericPlan> {
        let source = Arc::clone(&self.model);
        let g = plan.groups.len();
        let nodes = source.arena.len();
        let width = plan.separators.iter().map(Vec::len).max().unwrap_or(0);
        let counts = completions(width, &mut self.work)?;
        self.work
            .reserve_payload(2 * g + 1, 2 * g * std::mem::size_of::<usize>())?;
        let mut position = vec![0; g];
        for (i, &v) in plan.order.iter().enumerate() {
            position[v] = i;
        }
        let mut parent = vec![usize::MAX; g];
        for (i, sep) in plan.separators.iter().enumerate() {
            for &v in sep {
                self.work.charge(1, 0)?;
                parent[i] = parent[i].min(position[v]);
            }
            if parent[i] != usize::MAX && parent[i] <= i {
                return Err(Refusal::Source);
            }
            if counts[sep.len()][0] != plan.states[i] {
                return Err(Refusal::Source);
            }
        }
        // All remaining sizes/work are bounded before numeric table storage.
        // State generation <=3k, each extension scans g incoming scopes and
        // <=k original factors; projection scans <=k entries. The evaluator
        // visits every original child edge and node, not just collected edges.
        let states = plan
            .states
            .iter()
            .try_fold(0usize, |a, &b| a.checked_add(b).ok_or(Refusal::Budget))?;
        let mut ops = 0usize;
        for (i, sep) in plan.separators.iter().enumerate() {
            let mut projections = 0;
            for j in 0..i {
                if parent[j] == i {
                    projections += plan.separators[j].len() + 2;
                }
            }
            let each = 3 * sep.len() + 3 * (g + 2 * sep.len() + projections + 4) + 4;
            ops = ops
                .checked_add(plan.states[i].checked_mul(each).ok_or(Refusal::Budget)?)
                .ok_or(Refusal::Budget)?;
        }
        let edge_visits: usize = (0..nodes)
            .map(|i| match source.arena.get(ExprId(i)) {
                ExprNode::BinaryOp { .. } => 2,
                ExprNode::UnaryOp { .. } => 1,
                ExprNode::SumOver { terms } => terms.len(),
                _ => 0,
            })
            .sum();
        ops = ops
            .checked_add(20 * (nodes + edge_visits + g + source.n_vars + 1) + g * g)
            .ok_or(Refusal::Budget)?;
        let entries = states
            .checked_add(nodes + source.n_vars + 1)
            .ok_or(Refusal::Budget)?;
        let bytes = states
            .checked_mul(std::mem::size_of::<Rational>() + 1)
            .and_then(|n| {
                n.checked_add(
                    std::mem::size_of::<LabelRootProof>()
                        + g * std::mem::size_of::<Message>()
                        + g
                        + source.n_vars * 8
                        + nodes * (std::mem::size_of::<Option<Rational>>() + 1)
                        + (nodes + edge_visits + 1) * std::mem::size_of::<(ExprId, bool)>(),
                )
            })
            .ok_or(Refusal::Budget)?;
        // Binding publication reservation is charged on the same owner before
        // this plan. No arbitrary local headroom stands in for event costs.
        let (pub_ops, pub_entries, pub_bytes, pub_edges) = self.label_publication_cost;
        let fits = pub_edges <= 65_536 - self.work.edges
            && ops
                .checked_add(pub_ops)
                .is_some_and(|x| x <= 1_000_000 - self.work.ops)
            && entries
                .checked_add(pub_entries)
                .is_some_and(|x| x <= 262_144 - self.work.entries)
            && bytes
                .checked_add(entries * 128)
                .and_then(|x| x.checked_add(pub_bytes))
                .and_then(|x| x.checked_add(pub_entries.checked_mul(128)?))
                .is_some_and(|n| n <= 32 * 1024 * 1024 - self.work.payload);
        Ok(NumericPlan {
            counts,
            parent,
            ops,
            entries,
            bytes,
            edge_visits,
            fits,
        })
    }

    fn label_root_inner(&mut self) -> Result<Option<LabelRootProof>> {
        let Some(plan) = self.label_inventory_inner()? else {
            return Ok(None);
        };
        let source = Arc::clone(&self.model);
        let NumericPlan {
            counts,
            parent,
            entries,
            bytes,
            edge_visits,
            fits,
            ..
        } = self.label_numeric_plan(&plan)?;
        if !fits {
            return Err(Refusal::Budget);
        }
        let g = plan.groups.len();
        let nodes = source.arena.len();
        self.work.charge(1, entries)?;
        self.work.reserve_payload(1, bytes)?;
        let mut messages: Vec<Message> = Vec::with_capacity(g);
        let mut labels = vec![u8::MAX; g];
        let mut optimum = Rational::ZERO;
        for i in 0..g {
            let sep = &plan.separators[i];
            let a = plan.order[i];
            let mut msg = Message {
                minimum: Vec::with_capacity(plan.states[i]),
                choice: Vec::with_capacity(plan.states[i]),
            };
            for s in 0..plan.states[i] {
                let blocks = pattern(s, sep, &mut labels, &counts, &mut self.work)?;
                let mut best: Option<(Rational, u8)> = None;
                for c in 0..(blocks + 1).min(3) {
                    labels[a] = c as u8;
                    let mut value = Rational::ZERO;
                    for &v in sep {
                        self.work.charge(1, 0)?;
                        if labels[v] == c as u8 {
                            value = value.add(plan.weights[a * g + v], &mut self.work)?;
                        }
                    }
                    for j in 0..i {
                        self.work.charge(1, 0)?;
                        if parent[j] == i {
                            let (r, _, _) =
                                project(&plan.separators[j], &labels, &counts, &mut self.work)?;
                            value = value.add(
                                *messages[j].minimum.get(r).ok_or(Refusal::Source)?,
                                &mut self.work,
                            )?;
                        }
                    }
                    self.work.charge(1, 0)?;
                    let improve = match best {
                        None => true,
                        Some((b, _)) => less(value, b)?,
                    };
                    if improve {
                        best = Some((value, c as u8));
                    }
                }
                let (v, c) = best.ok_or(Refusal::Source)?;
                msg.minimum.push(v);
                msg.choice.push(c);
            }
            if parent[i] == usize::MAX {
                optimum = optimum.add(msg.minimum[0], &mut self.work)?;
            }
            messages.push(msg);
        }
        labels.fill(u8::MAX);
        for i in (0..g).rev() {
            let (r, map, blocks) = project(&plan.separators[i], &labels, &counts, &mut self.work)?;
            let choice = messages[i].choice[r] as usize;
            let concrete = if choice < blocks {
                map.iter()
                    .position(|&c| c as usize == choice)
                    .ok_or(Refusal::Source)?
            } else if choice == blocks && blocks < 3 {
                map.iter()
                    .position(|&c| c == u8::MAX)
                    .ok_or(Refusal::Source)?
            } else {
                return Err(Refusal::Source);
            };
            labels[plan.order[i]] = concrete as u8;
        }
        let mut point = vec![0.0; source.n_vars];
        for (v, group) in plan.groups.iter().enumerate() {
            point[group[labels[v] as usize]] = 1.0;
        }
        for (j, v) in source.variables.iter().enumerate() {
            self.work.charge(1, 0)?;
            if v.offset != j
                || v.size != 1
                || !v.shape.is_empty()
                || !matches!(v.var_type, VarType::Integer | VarType::Binary)
                || v.lb != [0.0]
                || v.ub != [1.0]
                || !matches!(point[j], 0.0 | 1.0)
            {
                return Err(Refusal::Source);
            }
        }
        if source.objective_sense != ObjectiveSense::Minimize {
            return Err(Refusal::Source);
        }
        let values = self.label_original_values(&point, nodes + edge_visits + 1)?;
        for row in &source.constraints {
            self.work.charge(1, 0)?;
            if row.sense != ConstraintSense::Eq
                || values[row.body.0] != Some(Rational::from_f64(row.rhs)?)
            {
                return Err(Refusal::Source);
            }
        }
        if values[source.objective.0] != Some(optimum) {
            return Err(Refusal::Source);
        }
        optimum.export()?;
        self.poll()?;
        Ok(Some(LabelRootProof {
            source,
            point,
            value: optimum,
        }))
    }

    // Independent exact evaluation of ORIGINAL expression roots and every child.
    // It never reads the collected coefficient/edge map or DP table.
    fn label_original_values(
        &mut self,
        point: &[f64],
        capacity: usize,
    ) -> Result<Vec<Option<Rational>>> {
        let source = Arc::clone(&self.model);
        let mut values: Vec<Option<Rational>> = vec![None; source.arena.len()];
        let mut active = vec![false; source.arena.len()];
        let mut stack = Vec::with_capacity(capacity);
        for root in
            std::iter::once(source.objective).chain(source.constraints.iter().map(|r| r.body))
        {
            stack.push((root, false));
            while let Some((id, done)) = stack.pop() {
                self.work.charge(1, 0)?;
                if values[id.0].is_some() {
                    continue;
                }
                let node = source.arena.get(id);
                if !done {
                    if active[id.0] {
                        return Err(Refusal::Source);
                    }
                    active[id.0] = true;
                    stack.push((id, true));
                    match node {
                        ExprNode::BinaryOp { left, right, .. } => {
                            stack.push((*right, false));
                            stack.push((*left, false));
                        }
                        ExprNode::UnaryOp { operand, .. } => stack.push((*operand, false)),
                        ExprNode::SumOver { terms } => {
                            stack.extend(terms.iter().rev().map(|&c| (c, false)))
                        }
                        _ => {}
                    }
                    continue;
                }
                let child = |id: ExprId| values[id.0].ok_or(Refusal::Source);
                let value = match node {
                    ExprNode::Constant(x) => Rational::from_f64(*x)?,
                    ExprNode::Variable { index, .. } => {
                        Rational::from_f64(point[source.variables[*index].offset])?
                    }
                    ExprNode::UnaryOp {
                        op: UnOp::Neg,
                        operand,
                    } => child(*operand)?.neg(&mut self.work)?,
                    ExprNode::BinaryOp { op, left, right } => {
                        let (a, b) = (child(*left)?, child(*right)?);
                        match op {
                            BinOp::Add => a.add(b, &mut self.work)?,
                            BinOp::Sub => a.add(b.neg(&mut self.work)?, &mut self.work)?,
                            BinOp::Mul => a.mul(b, &mut self.work)?,
                            BinOp::Div => a.div(b, &mut self.work)?,
                            _ => return Err(Refusal::Source),
                        }
                    }
                    ExprNode::SumOver { terms } => {
                        let mut a = Rational::ZERO;
                        for &t in terms {
                            a = a.add(child(t)?, &mut self.work)?;
                        }
                        a
                    }
                    _ => return Err(Refusal::Source),
                };
                values[id.0] = Some(value);
                active[id.0] = false;
            }
        }
        self.poll()?;
        Ok(values)
    }
}

fn less(a: Rational, b: Rational) -> Result<bool> {
    let left = a.n.checked_mul(b.d).ok_or(Refusal::Arithmetic)?;
    let right = b.n.checked_mul(a.d).ok_or(Refusal::Arithmetic)?;
    Rational::new(left, 1)?;
    Rational::new(right, 1)?;
    Ok(left < right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::ModelBuilder;

    // Independent full labelled enumeration; no quotient/message/rank helper.
    fn source(g: usize, edges: &[(usize, usize, f64)]) -> ModelRepr {
        let mut b = ModelBuilder::new();
        for j in 0..3 * g {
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
            let body = b.arena.add(ExprNode::SumOver {
                terms: chunk.to_vec(),
            });
            b.constraints.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 1.0,
                name: None,
            });
        }
        let mut terms = Vec::new();
        for &(a, c, w) in edges {
            for k in 0..3 {
                let product = b.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: x[3 * a + k],
                    right: x[3 * c + k],
                });
                let weight = b.arena.add(ExprNode::Constant(w));
                terms.push(b.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: weight,
                    right: product,
                }));
            }
        }
        b.objective = Some(b.arena.add(ExprNode::SumOver { terms }));
        b.objective_sense = ObjectiveSense::Minimize;
        b.build()
    }

    #[test]
    fn complete_signed_tied_disconnected_proofs_match_independent_exhaustion() {
        let cases = [
            vec![],
            vec![(0, 1, -3.0), (2, 3, 2.0)],
            vec![(0, 1, 2.0), (1, 2, 2.0), (0, 2, 2.0)],
            vec![
                (0, 1, 4.0),
                (1, 2, -5.0),
                (2, 3, 3.0),
                (0, 3, -2.0),
                (0, 2, 1.0),
            ],
        ];
        for edges in cases {
            let m = source(4, &edges);
            let mut best = f64::INFINITY;
            for code in 0..3usize.pow(4) {
                let mut labels = [0; 4];
                let mut n = code;
                for c in &mut labels {
                    *c = n % 3;
                    n /= 3;
                }
                let value: f64 = edges
                    .iter()
                    .map(|&(a, b, w)| if labels[a] == labels[b] { w } else { 0.0 })
                    .sum();
                best = best.min(value);
            }
            let mut c = Context::new(&m, None).unwrap();
            let proof = c.label_root_proof().unwrap().unwrap();
            let (value, point) = proof.export(&mut c).unwrap();
            assert_eq!(value, best);
            assert_eq!(m.arena.evaluate(m.objective, &point), best);
            assert!(point
                .chunks(3)
                .all(|chunk| chunk.iter().sum::<f64>() == 1.0));
            proof.validate(&mut c, &point, value).unwrap();
        }
    }

    #[test]
    fn every_quotient_state_is_unique_complete_and_projects_under_renaming() {
        let mut w = Work::default();
        let counts = completions(6, &mut w).unwrap();
        for k in 0..=6 {
            let scope: Vec<_> = (0..k).collect();
            let mut generated = std::collections::BTreeSet::new();
            for s in 0..counts[k][0] {
                let mut labels = vec![0; k];
                pattern(s, &scope, &mut labels, &counts, &mut w).unwrap();
                assert_eq!(project(&scope, &labels, &counts, &mut w).unwrap().0, s);
                assert!(generated.insert(labels));
            }
            let mut exhaustive = std::collections::BTreeSet::new();
            for mut n in 0..3usize.pow(k as u32) {
                let mut labels = vec![0; k];
                let mut map = [u8::MAX; 3];
                let mut next = 0;
                for c in &mut labels {
                    let v = n % 3;
                    n /= 3;
                    if map[v] == u8::MAX {
                        map[v] = next;
                        next += 1;
                    }
                    *c = map[v];
                }
                exhaustive.insert(labels);
            }
            assert_eq!(generated, exhaustive);
            for labels in generated {
                let renamed: Vec<_> = labels.iter().map(|c| (c + 1) % 3).collect();
                assert_eq!(
                    project(&scope, &labels, &counts, &mut w).unwrap().0,
                    project(&scope, &renamed, &counts, &mut w).unwrap().0
                );
            }
        }
    }

    #[test]
    fn strict_original_value_refuses_unexportable_exact_sum() {
        // All three negative edges are attained together. Exact -2^53-1 is
        // unrepresentable although every source coefficient strictly exports.
        let m = source(3, &[(0, 1, -9007199254740992.0), (1, 2, -1.0)]);
        let mut c = Context::new(&m, None).unwrap();
        assert!(matches!(c.label_root_proof(), Err(Refusal::Export)));
        assert_eq!(c.refusal(), Some(Refusal::Export));
    }

    #[test]
    fn witness_scalar_foreign_owner_and_deadline_revoke_authority() {
        let m = source(2, &[(0, 1, -1.0)]);
        let mut c = Context::new(&m, None).unwrap();
        let p = c.label_root_proof().unwrap().unwrap();
        let (v, x) = p.export(&mut c).unwrap();
        let mut foreign = Context::new(&m, None).unwrap();
        assert_eq!(p.validate(&mut foreign, &x, v), Err(Refusal::Source));
        assert_eq!(p.validate(&mut c, &x, v + 1.0), Err(Refusal::Source));
        assert_eq!(c.refusal(), Some(Refusal::Source));
        let mut c = Context::new(&m, None).unwrap();
        let p = c.label_root_proof().unwrap().unwrap();
        c.set_deadline(Some(Instant::now()));
        assert_eq!(p.export(&mut c).err(), Some(Refusal::Budget));
        assert_eq!(c.refusal(), Some(Refusal::Budget));
    }

    #[test]
    fn prior_work_can_prevent_storage_without_refund() {
        let m = source(2, &[(0, 1, 1.0)]);
        let mut c = Context::new(&m, None).unwrap();
        c.work.payload = 32 * 1024 * 1024 - 1024;
        assert!(matches!(c.label_root_proof(), Err(Refusal::Budget)));
        let after = c.stats();
        assert!(matches!(c.label_root_proof(), Err(Refusal::Budget)));
        assert_eq!(c.stats().payload, after.payload);
    }
}
