# Exact assignment clique counts

`DISCOPT_GRID_COUNTS` switches an exact presolver. It is on by default;
`DISCOPT_GRID_COUNTS=0` turns it off. It recognizes the complete model, without using instance names or
reference answers, and leaves unsupported models unchanged.

Each scalar variable is binary or integer with its full domain `[0, 1]`.
The only rows are disjoint, unweighted exactly-one assignments, with the same
number of choices in each row. Every variable belongs to one row. The
minimization objective is a scalar quadratic polynomial. Its positive pair
terms form complete group cliques, each containing one variable per row.
For a common permutation of the rows, every group has pair weights
`a_g |i-j| + b_g`, where `a_g,b_g >= 0`, and a uniform linear cost `c_g`.
Every coefficient comparison uses exact rational arithmetic on the supplied
binary64 constants. Binary squares contribute to the linear cost.

For `k` selected items in a group, sorted positions `p_1 < ... < p_k`
satisfy `p_j-p_i >= j-i`. Its cost is therefore at least

```
C_g(k) = c_g k + a_g (k^3-k)/6 + b_g k(k-1)/2.
```

The identity for the distance sum follows by counting each spacing between
successive positions in `i(k-i)` pairs; summing `i(k-i)` for `i=1,...,k-1`
gives `(k^3-k)/6`. Consecutive positions attain this bound. For any counts
whose sum is the number of items, consecutive disjoint blocks in the common
order attain all group bounds simultaneously and satisfy every assignment.

The next marginal cost after `k` items is
`c_g + a_g k(k+1)/2 + b_g k`. It is nondecreasing because its next difference
is `a_g(k+1)+b_g >= 0`. Selecting the globally cheapest next marginal
therefore selects the cheapest prefix-closed collection of the required
size. Equivalently, every selected marginal is at most every unselected
next marginal. An exchange of any items between two groups cannot reduce
the resulting total cost. This proves optimality of the counts. Ties allow
multiple optima and do not imply unique-variable fixing.

The implementation checks that marginal boundary independently, reconstructs
the consecutive-block point, verifies every exact assignment, and checks
that the original objective polynomial equals the count lower bound.
It publishes a direct result only if the exact optimum is representable
as a finite binary64 number. It never edits the model or fixes variables.

Recognition accepts only polynomial syntax with scalar constants, model
variables, addition, subtraction, negation, multiplication, nonzero literal
constant division, and literal powers 0, 1, or 2. A separate traversal visits
every operand before algebraic cancellation: `0*(1/x)` and `(1/x)**0`
decline, so a domain restriction cannot disappear under a zero multiplier
or exponent. Opaque builders, extra relations and guarded model semantics
decline. Callbacks, explicit non-B&B solver/decomposition requests, and
unsupported solve options keep their ordinary route.

The optional work has a one-second budget inside the remaining solve limit,
plus fixed limits of 512 variables, 128 items, 10,000 polynomial terms,
200,000 work units, 512 coefficient bits, and 16 nested product factors.
An incomplete recognition attempt publishes nothing. The declared affected
subset consists of models meeting the structural contract above; in the
current MINLPLib set the expected members are `graphpart_clique-20`, `-30`,
`-40`, `-50`, `-60`, and `-70`.

The polynomial parser accumulates additive scales in topological order and
memoizes completed factors, so shared expression subgraphs are processed
without expanding every root-to-leaf path. It checks the work and fanout
limits before scheduling children, and the coefficient-size limit before
propagating each accumulated scale.
