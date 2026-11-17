//! Run the discrete kernel on a trusted decoded fixture for local diagnostics.
//! The whitespace format is I J N W q alpha, caps, widths, demands, fees, then
//! N content vectors. Costs are integer numerators of a common exact scale.
//! q=0 means no knife row. This does not recognize or certify a solver model.
use discopt_core::trim_loss_cells::{search, Budget, Outcome, Problem};
use num_bigint::BigInt;
use num_rational::BigRational;
use std::{fs, time::Duration};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let source = fs::read_to_string(&args[1]).unwrap();
    let mut values = source.split_whitespace();
    let mut read = || values.next().unwrap().parse::<BigInt>().unwrap();
    let i: usize = read().try_into().unwrap();
    let j: usize = read().try_into().unwrap();
    let n: usize = read().try_into().unwrap();
    let width: i64 = read().try_into().unwrap();
    let knife: i64 = read().try_into().unwrap();
    let alpha = BigRational::from_integer(read());
    let caps = (0..j).map(|_| read().try_into().unwrap()).collect();
    let weights = (0..i).map(|_| read().try_into().unwrap()).collect();
    let demand = (0..i).map(|_| read().try_into().unwrap()).collect();
    let fees = (0..j).map(|_| BigRational::from_integer(read())).collect();
    let patterns = (0..n)
        .map(|_| (0..i).map(|_| read().try_into().unwrap()).collect())
        .collect();
    let p = Problem {
        caps,
        weights,
        demand,
        patterns,
        width,
        knife: (knife > 0).then_some(knife),
        offset: BigRational::from_integer(0.into()),
        alpha,
        fees,
    };
    let mut budget = Budget::new(Duration::from_secs(60));
    let result = search(&p, &mut budget, &mut || false);
    match result {
        Outcome::Witness {
            cost,
            columns,
            verdicts,
        } => {
            println!(
                "result cost={cost} work={} seconds={:.6}",
                budget.work(),
                budget.elapsed().as_secs_f64()
            );
            for v in verdicts {
                println!("cell {} {} {}", v.rolls, v.slots, v.feasible);
            }
            for c in columns {
                println!("witness {} {:?}", c.multiplicity, c.pattern);
            }
        }
        other => {
            println!(
                "result {other:?} work={} seconds={:.6}",
                budget.work(),
                budget.elapsed().as_secs_f64()
            );
            std::process::exit(1);
        }
    }
}
