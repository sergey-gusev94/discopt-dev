//! Bounded floating proposals for the independently checked rectangle-layout route.
//! These values carry no bound or feasibility authority; the adapter checks exact duals.

fn position(c: f64, e: f64, b: f64, lo: f64, hi: f64) -> f64 {
    (-(e + b) / (2.0 * c)).max(lo).min(hi)
}

/// Produce coordinate-dual proposals for a positive diagonal quadratic with L1
/// edges and difference rows. At most 32 coordinates, 240 edges, 240 rows and
/// 128 sweeps are admitted. Parent multipliers are copied, never modified.
/// The caller must independently verify every reported bound and point.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn propose(
    c: &[f64],
    e: &[f64],
    lo: &[f64],
    hi: &[f64],
    edges: &[(usize, usize, f64)],
    rows: &[(usize, usize, f64)],
    old_tau: &[f64],
    old_mu: &[f64],
    sweeps: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = c.len();
    if n == 0
        || n > 32
        || e.len() != n
        || lo.len() != n
        || hi.len() != n
        || edges.len() > 240
        || rows.len() > 240
        || sweeps > 128
        || (!old_tau.is_empty() && old_tau.len() != edges.len())
        || old_mu.len() > rows.len()
    {
        return None;
    }
    for i in 0..n {
        if !c[i].is_finite()
            || c[i] <= 0.0
            || !e[i].is_finite()
            || !lo[i].is_finite()
            || !hi[i].is_finite()
            || lo[i] > hi[i]
        {
            return None;
        }
    }
    if edges
        .iter()
        .any(|&(i, j, w)| i >= n || j >= n || i == j || !w.is_finite() || w < 0.0)
        || rows
            .iter()
            .any(|&(i, j, d)| i >= n || j >= n || i == j || !d.is_finite())
    {
        return None;
    }
    let mut tau = vec![0.0; edges.len()];
    if !old_tau.is_empty() {
        tau.copy_from_slice(old_tau);
    }
    let mut mu = vec![0.0; rows.len()];
    mu[..old_mu.len()].copy_from_slice(old_mu);
    let mut b = vec![0.0; n];
    for (k, &(i, j, w)) in edges.iter().enumerate() {
        if !tau[k].is_finite() {
            return None;
        }
        tau[k] = tau[k].max(-w).min(w);
        b[i] += tau[k];
        b[j] -= tau[k];
    }
    for (k, &(i, j, _)) in rows.iter().enumerate() {
        if !mu[k].is_finite() {
            return None;
        }
        mu[k] = mu[k].max(0.0);
        b[i] += mu[k];
        b[j] -= mu[k];
    }
    let maximize =
        |i: usize, j: usize, bi: f64, bj: f64, d: f64, lower: f64, upper: f64| -> Option<f64> {
            let derivative = |t: f64| {
                position(c[i], e[i], bi + t, lo[i], hi[i])
                    - position(c[j], e[j], bj - t, lo[j], hi[j])
                    + d
            };
            if derivative(lower) <= 0.0 {
                return Some(lower);
            }
            let mut points = vec![lower];
            if upper.is_finite() {
                points.push(upper);
            }
            for t in [
                -2.0 * c[i] * lo[i] - e[i] - bi,
                -2.0 * c[i] * hi[i] - e[i] - bi,
                2.0 * c[j] * lo[j] + e[j] + bj,
                2.0 * c[j] * hi[j] + e[j] + bj,
            ] {
                if t.is_finite() && t >= lower && t <= upper {
                    points.push(t);
                }
            }
            points.sort_by(f64::total_cmp);
            for pair in points.windows(2) {
                let (a, z) = (pair[0], pair[1]);
                let da = derivative(a);
                let dz = derivative(z);
                if dz <= 0.0 {
                    return Some(if da == dz {
                        a
                    } else {
                        (a + (z - a) * da / (da - dz)).max(a).min(z)
                    });
                }
            }
            if upper.is_finite() {
                Some(upper)
            } else if derivative(*points.last()?) <= 1e-10 {
                points.last().copied()
            } else {
                None
            }
        };
    for _ in 0..sweeps {
        for (k, &(i, j, w)) in edges.iter().enumerate() {
            let bi = b[i] - tau[k];
            let bj = b[j] + tau[k];
            let t = maximize(i, j, bi, bj, 0.0, -w, w)?;
            tau[k] = t;
            b[i] = bi + t;
            b[j] = bj - t;
        }
        for (k, &(i, j, d)) in rows.iter().enumerate() {
            let bi = b[i] - mu[k];
            let bj = b[j] + mu[k];
            let t = maximize(i, j, bi, bj, d, 0.0, f64::INFINITY)?;
            mu[k] = t;
            b[i] = bi + t;
            b[j] = bj - t;
        }
    }
    let x: Vec<_> = (0..n)
        .map(|i| position(c[i], e[i], b[i], lo[i], hi[i]))
        .collect();
    if x.iter().chain(&tau).chain(&mu).any(|v| !v.is_finite()) {
        return None;
    }
    Some((x, tau, mu))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundary_and_warm_start() {
        let (x, t, m) = propose(
            &[1.0, 1.0],
            &[20.0, 20.0],
            &[0.0, 0.0],
            &[38.0, 38.0],
            &[],
            &[(0, 1, 5.0)],
            &[],
            &[],
            32,
        )
        .unwrap();
        assert_eq!(x, vec![0.0, 5.0]);
        assert_eq!(m, vec![30.0]);
        let next = propose(
            &[1.0, 1.0],
            &[20.0, 20.0],
            &[0.0, 0.0],
            &[38.0, 38.0],
            &[],
            &[(0, 1, 5.0)],
            &t,
            &m,
            8,
        )
        .unwrap();
        assert_eq!(next.0, x);
        assert_eq!(next.2, m);
    }
    #[test]
    fn invalid_input_refuses() {
        assert!(propose(&[0.0], &[0.0], &[0.0], &[1.0], &[], &[], &[], &[], 1).is_none());
        assert!(propose(
            &[1.0],
            &[0.0],
            &[0.0],
            &[1.0],
            &[(0, 1, 1.0)],
            &[],
            &[],
            &[],
            1
        )
        .is_none());
    }
}
