//! Bridge for the bounded exact pattern-cell kernel; called only by its adapter.
use discopt_core::trim_loss_cells::{Budget, Outcome, Problem};
use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::prelude::*;
use std::time::Duration;
type Pair = (String, String);
type Answer = (
    String,
    String,
    String,
    Vec<(i64, Vec<i64>)>,
    Vec<(i64, usize, bool)>,
    u64,
);
fn rational((n, d): Pair) -> PyResult<BigRational> {
    let n = n
        .parse::<BigInt>()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("numerator"))?;
    let d = d
        .parse::<BigInt>()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("denominator"))?;
    if d <= BigInt::from(0) || n.bits() > 2048 || d.bits() > 2048 {
        return Err(pyo3::exceptions::PyValueError::new_err("rational size"));
    }
    Ok(BigRational::new(n, d))
}
/// Search certified decoded data, retaining the caller's cumulative budget.
#[pyfunction]
#[pyo3(signature=(caps,weights,demand,patterns,width,knife,offset,alpha,fees,remaining,elapsed,charged,storage,reserve_work,reserve_seconds))]
#[allow(clippy::too_many_arguments)]
pub fn trim_loss_search(
    py: Python<'_>,
    caps: Vec<i64>,
    weights: Vec<i64>,
    demand: Vec<i64>,
    patterns: Vec<Vec<i64>>,
    width: i64,
    knife: Option<i64>,
    offset: Pair,
    alpha: Pair,
    fees: Vec<Pair>,
    remaining: f64,
    elapsed: f64,
    charged: u64,
    storage: usize,
    reserve_work: u64,
    reserve_seconds: f64,
) -> PyResult<Answer> {
    if !remaining.is_finite()
        || !elapsed.is_finite()
        || elapsed < 0.0
        || remaining < 0.0
        || !reserve_seconds.is_finite()
        || reserve_seconds < 0.0
    {
        return Err(pyo3::exceptions::PyValueError::new_err("time budget"));
    }
    let p = Problem {
        caps,
        weights,
        demand,
        patterns,
        width,
        knife,
        offset: rational(offset)?,
        alpha: rational(alpha)?,
        fees: fees.into_iter().map(rational).collect::<PyResult<_>>()?,
    };
    let mut b = match Budget::resume(
        Duration::try_from_secs_f64(remaining)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("time budget"))?,
        Duration::try_from_secs_f64(elapsed)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("time budget"))?,
        charged,
        storage,
    ) {
        Ok(b) => b,
        Err(reason) => {
            return Ok((
                format!("refused:{reason:?}"),
                String::new(),
                String::new(),
                vec![],
                vec![],
                charged,
            ))
        }
    };
    if let Err(reason) = b.reserve_verification(
        reserve_work,
        Duration::try_from_secs_f64(reserve_seconds)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("time budget"))?,
    ) {
        return Ok((
            format!("refused:{reason:?}"),
            String::new(),
            String::new(),
            vec![],
            vec![],
            b.work(),
        ));
    }
    let mut signal_error = None;
    let result = py.allow_threads(|| {
        discopt_core::trim_loss_cells::search(&p, &mut b, &mut || {
            Python::with_gil(|gil| match gil.check_signals() {
                Ok(()) => false,
                Err(e) => {
                    signal_error = Some(e);
                    true
                }
            })
        })
    });
    if let Some(error) = signal_error {
        return Err(error);
    }
    let (kind, cost, columns, verdicts) = match result {
        Outcome::Witness {
            cost,
            columns,
            verdicts,
        } => ("witness".to_owned(), Some(cost), columns, verdicts),
        Outcome::Frontier {
            cost,
            reason,
            verdicts,
        } => (format!("frontier:{reason:?}"), Some(cost), vec![], verdicts),
        Outcome::Refused(reason) => (format!("refused:{reason:?}"), None, vec![], vec![]),
    };
    let (n, d) = cost
        .map(|q| (q.numer().to_string(), q.denom().to_string()))
        .unwrap_or_default();
    Ok((
        kind,
        n,
        d,
        columns
            .into_iter()
            .map(|c| (c.multiplicity, c.pattern))
            .collect(),
        verdicts
            .into_iter()
            .map(|v| (v.rolls, v.slots, v.feasible))
            .collect(),
        b.work(),
    ))
}
