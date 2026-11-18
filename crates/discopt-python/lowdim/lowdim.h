/* Certified box minimization. C ABI; no solver objects. */
#ifndef MINLP_CERTIFIED_LOWDIM_H
#define MINLP_CERTIFIED_LOWDIM_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum LDOpcode { LD_CONST, LD_VAR, LD_ADD, LD_MUL, LD_DIV, LD_POW, LD_EXP, LD_LOG, LD_SQRT, LD_ABS, LD_TANH };
/* Binary operations use a,b; unary operations use a; CONST/VAR/POW use value.
 * Every reference must precede its node. POW has a constant integral exponent. */
struct LDNode {
   int op, a, b;
   double value;
};
struct LDInput {
   const struct LDNode *nodes;
   int nnode, nvar, objective;
   const double *lo, *hi;
   double seconds, absolute_gap, relative_gap;
   double old_lower;
   double probe_seconds; /* capture time already spent; 0.045 s deadline plus cleanup reserve */
};
enum LDStatus { LD_REFUSED, LD_BOUND, LD_GAP };
struct LDOutput {
   int status, dimension, radial_terms;
   double lower, upper, seconds;
   unsigned long long operations, cells;
   /* The caller supplies nvar doubles. Unwritten on refusal. */
   double *point;
};
/* No errors escape the ABI. Refusal has no model or argument side effects. */
int ld_minimize(const struct LDInput *, struct LDOutput *);
const char *ld_version(void);
/* Packed scalar DAG: 1 constant, 2 variable, 3/4 add/sub, 5/6 mul/div,
 * 7 binary power (literal exponent), 8 neg, 9 abs, 10 n-ary sum,
 * 20 exp, 21 log, 24 sqrt, 33 tanh, 34 abs. Unreachable nodes are ignored.
 * All child references precede their node. ptr has nnode+1 entries. */
struct LDPacked {
   const int *op;
   const int64_t *a, *b;
   const double *k;
   const int64_t *args, *ptr;
   int nnode, narg, root;
};
/* The base supplies bounds, budgets and tolerances; its tape fields are ignored except objective, which is
 * the sign +1/-1. Row-free input only. Normalization is charged to the same proof probe. */
int ld_minimize_packed(const struct LDPacked *, const struct LDInput *, struct LDOutput *);
#ifdef __cplusplus
}
#endif
#endif
