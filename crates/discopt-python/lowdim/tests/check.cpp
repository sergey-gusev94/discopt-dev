#include "../lowdim.cpp"
#include <cassert>
#include <iostream>
#include <cstdlib>
#include <new>
static bool count_allocations = false;
static std::size_t allocated_bytes = 0;
void *operator new(std::size_t n) {
   if (count_allocations) allocated_bytes += n;
   if (void *p = std::malloc(n ? n : 1)) return p;
   throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
using namespace lowdim;
static bool contains(I a, Q x) { return Q(a.l) <= x && x <= Q(a.h); }
static LDOutput run(std::vector<LDNode> &tape, int root, std::vector<double> &lo, std::vector<double> &hi,
                    std::vector<double> &point) {
   LDInput in{tape.data(),
              int(tape.size()),
              int(lo.size()),
              root,
              lo.data(),
              hi.data(),
              60,
              1e-9,
              0,
              -INFINITY,
              0};
   LDOutput out{};
   out.point = point.data();
   ld_minimize(&in, &out);
   return out;
}
int main() {
   // Exact arithmetic really is exact in the benchmark's GMP/MPFR-off build.
   Q big = Q(1);
   for (int j = 0; j < 120; ++j)
      big *= 2;
   assert(big + 1 - big == 1);
   assert(contains(rational(Q(1) / 3), Q(1) / 3));
   for (double x : {-100., -1., -.125, 0., .125, 1., 100.}) {
      I e = exp(I(x));
      assert(e.l <= std::exp(x) && std::exp(x) <= e.h);
   }
   for (double x : {1e-200, .5, 1., 2., 1e200}) {
      I l = log(I(x));
      assert(l.l <= std::log(x) && std::log(x) <= l.h);
   }
   I den = I(1) + I(1);
   I z = (I(2) - I(1)) / (I(2) + I(1));
   assert(z.l <= 1. / 3 && z.h >= 1. / 3);
   assert(root(I(0, 1)).l == 0);
   Budget exponent_budget;
   budget = &exponent_budget;
   exp(I(-1024));
   budget = nullptr;
   assert(exponent_budget.ops >= 13); // exponent range reduction is charged

   // Exact powers cannot grow uncharged through many oversized operands.
   Budget exact_budget;
   budget = &exact_budget;
   Program too_large;
   too_large.nodes = {{LD_CONST, -1, -1, 1e300}, {LD_POW, 0, -1, 32}};
   bool bit_refused = false;
   try {
      too_large.exact(1);
   } catch (const Refused &) {
      bit_refused = true;
   }
   budget = nullptr;
   assert(bit_refused && exact_budget.elapsed() < .05);
   // Natural, mean-value and Taylor bounds, including indefinite and singular
   // face systems. Unresolved faces retain a lower bound rather than vanish.
   Vec g{};
   Mat H{};
   std::array<double, 3> rho{1, 1, 1};
   H[0][0] = I(-2);
   H[1][1] = I(0);
   assert(quadratic_lower(g, H, rho, 2) <= -1);
   std::vector<LDNode> t{{LD_VAR, -1, -1, 0}, {LD_POW, 0, -1, 2}};
   std::vector<double> lo{-1}, hi{1}, point(1, 99);
   auto r = run(t, 1, lo, hi, point);
   assert(r.status == LD_GAP && r.lower <= 0 && r.upper >= 0 && r.upper - r.lower <= 1e-9 && point[0] == 0);
   // Packed scalar tapes preserve the exact expression and objective sign.
   std::vector<int> op{2, 1, 7};
   std::vector<int64_t> pa{-1, -1, 0}, pb{-1, -1, 1}, ptr(4, 0);
   std::vector<double> constants{0, 2, 0};
   LDPacked packed{op.data(), pa.data(), pb.data(), constants.data(), nullptr, ptr.data(), 3, 0, 2};
   LDInput packed_input{nullptr, 0, 1, 1, lo.data(), hi.data(), 60, 1e-9, 0, -INFINITY, 0};
   LDOutput packed_result{};
   packed_result.point = point.data();
   assert(ld_minimize_packed(&packed, &packed_input, &packed_result) == LD_GAP);
   assert(packed_result.lower <= 0 && packed_result.upper >= 0 && point[0] == 0);
   packed_input.objective = -1;
   assert(ld_minimize_packed(&packed, &packed_input, &packed_result) == LD_GAP);
   assert(packed_result.lower <= -1 && packed_result.upper >= -1);
   packed_input.objective = 1;
   // A long left-deep sum is balanced, rather than refused for recursion depth.
   op = {1}; pa = {-1}; pb = {-1}; constants = {0};
   for (int i = 1; i < 600; ++i) {
      op.push_back(3); pa.push_back(i - 1); pb.push_back(0); constants.push_back(0);
   }
   ptr.resize(601, 0);
   packed = {op.data(), pa.data(), pb.data(), constants.data(), nullptr, ptr.data(), 600, 0, 599};
   assert(ld_minimize_packed(&packed, &packed_input, &packed_result) == LD_GAP);
   assert(packed_result.lower == 0 && packed_result.upper == 0);
   point[0] = 99;
   pa[599] = 599; // forward/self reference: no partial result or point write
   assert(ld_minimize_packed(&packed, &packed_input, &packed_result) == LD_REFUSED);
   assert(point[0] == 99);
   // SCIP's negation is a sum with a literal zero first. Both operands of
   // coefficient addition must discard zeros for the radial EXP match.
   std::vector<LDNode> negated{
      {LD_VAR,-1,-1,0}, {LD_POW,0,-1,2}, {LD_SQRT,1,-1,0},
      {LD_CONST,-1,-1,1}, {LD_CONST,-1,-1,2}, {LD_MUL,4,2,0},
      {LD_ADD,3,5,0}, {LD_CONST,-1,-1,1.25}, {LD_MUL,7,1,0},
      {LD_ADD,6,8,0}, {LD_CONST,-1,-1,-2}, {LD_MUL,10,2,0},
      {LD_CONST,-1,-1,0}, {LD_ADD,12,11,0}, {LD_EXP,13,-1,0},
      {LD_MUL,9,14,0}, {LD_CONST,-1,-1,-1}, {LD_MUL,16,15,0}};
   auto radial_negation = run(negated, 17, lo, hi, point);
   assert(radial_negation.status == LD_GAP && radial_negation.radial_terms == 1);
   assert(radial_negation.lower <= -1 && radial_negation.upper >= -1);
   negated[13].a = 11; negated[13].b = 12;
   radial_negation = run(negated, 17, lo, hi, point);
   assert(radial_negation.status == LD_GAP && radial_negation.radial_terms == 1);
   // A resource refusal never writes a caller's point.
   LDInput in{t.data(), int(t.size()), 1, 1, lo.data(), hi.data(), 60, 1e-9, 0, -INFINITY, .05};
   LDOutput refused{};
   point[0] = 99;
   refused.point = point.data();
   ld_minimize(&in, &refused);
   assert(refused.status == LD_REFUSED && point[0] == 99);
   // Unsupported floating-point modes refuse without touching the point.
   in.probe_seconds = 0;
   int rounding = std::fegetround();
   std::fesetround(FE_UPWARD);
   ld_minimize(&in, &refused);
   std::fesetround(rounding);
   assert(refused.status == LD_REFUSED && point[0] == 99);
#if defined(__SSE2__)
   auto control = _mm_getcsr();
   _mm_setcsr(control | (1u << 15) | (1u << 6));
   ld_minimize(&in, &refused);
   _mm_setcsr(control);
   assert(refused.status == LD_REFUSED && point[0] == 99);
#endif
   // A host number cannot become a pruning incumbent. old_lower controls
   // admission only, even when it is inconsistent with this source problem.
   in.old_lower = 100;
   in.probe_seconds = 0;
   ld_minimize(&in, &refused);
   assert(refused.lower <= 0 && refused.upper >= 0);
   // An actual cover/upper crossing is a failed certificate, never clamped.
   Program broken;
   broken.d = 1;
   broken.root = 1;
   broken.nodes.assign(t.begin(), t.end());
   broken.box = {I(-1, 1)};
   Search crossing(broken);
   crossing.U = 0;
   Cell bad;
   bad.box[0] = I(-1, 1);
   bad.lower = 1;
   bool failed = false;
   try {
      crossing.bound(bad);
   } catch (const std::logic_error &) {
      failed = true;
   }
   assert(failed);
   // Exhaustion is checked before bulk allocation, including the preparation
   // depth/memo buffers and the whole Jet tape. Count actual allocator calls.
   std::vector<LDNode> large(50000, {LD_CONST, -1, -1, 0});
   double lower = 0, upper = 1;
   LDInput large_input{large.data(), 50000, 1, 0, &lower, &upper, 60, 1e-9, 0, -INFINITY, 0};
   Budget work;
   work.limit = 10;
   work.cap = 50000;
   budget = &work;
   allocated_bytes = 0; count_allocations = true;
   bool stopped = false;
   try { prepare(large_input); } catch (const Interrupted &) { stopped = true; }
   count_allocations = false; budget = nullptr;
   assert(stopped && allocated_bytes == 0 && work.storage->live == 0);
   Program large_program;
   large_program.nodes.assign(large.begin(), large.end());
   large_program.root = 0;
   work.ops = 0; work.cap = 0;
   budget = &work; allocated_bytes = 0; count_allocations = true; stopped = false;
   try { evaluate(large_program, {}, false); } catch (const Interrupted &) { stopped = true; }
   count_allocations = false; budget = nullptr;
   assert(stopped && allocated_bytes == 0);
   work.ops = 0; work.cap = 1000000; work.storage->limit = 1024;
   budget = &work; allocated_bytes = 0; count_allocations = true; stopped = false;
   try { evaluate(large_program, {}, false); } catch (const Interrupted &) { stopped = true; }
   count_allocations = false; budget = nullptr;
   assert(stopped && allocated_bytes == 0 && work.storage->live == 0);
   Budget packed_work;
   packed_work.limit = 10; packed_work.cap = 0;
   budget = &packed_work; allocated_bytes = 0; count_allocations = true; stopped = false;
   try { PackedImport importing(packed); } catch (const Interrupted &) { stopped = true; }
   count_allocations = false; budget = nullptr;
   assert(stopped && allocated_bytes == 0 && packed_work.storage->live == 0);
   // Capacity growth counts both the old and the new live buffer, and releases
   // each exactly once. The same allocator counts multiprecision limb storage.
   Budget storage;
   storage.limit = 10; storage.cap = 1000000;
   budget = &storage;
   {
      Vector<int> live(4);
      auto first_bytes = storage.storage->live;
      live.reserve(16);
      assert(storage.storage->peak >= first_bytes + 16 * sizeof(int) + 64);
      assert(storage.storage->live == 16 * sizeof(int) + 64);
      Q limb_value = 1;
      for (int i = 0; i < 200; ++i) limb_value *= 2;
      assert(storage.storage->live > 16 * sizeof(int) + 64);
   }
   assert(storage.storage->live == 0);
   assert(storage.storage->limit == Storage::probe_limit);
   storage.admit(true);
   assert(storage.storage->limit == Storage::refinement_limit);
   budget = nullptr;
   // A child interrupted after the left proof never removes its parent cover.
   Program parent_program;
   parent_program.d = 1; parent_program.root = 1;
   parent_program.nodes = {{LD_VAR, -1, -1, 0}, {LD_POW, 0, -1, 2}};
   parent_program.box = {I(-1, 1)}; parent_program.original_bounds = parent_program.box;
   parent_program.free = {0};
   Budget child;
   child.limit = 10; child.cap = 1000000;
   budget = &child;
   {
      Search search(parent_program);
      Cell parent; parent.box[0] = I(-1, 1); parent.lower = 0;
      search.heap.push(parent); search.heap.reserve_growth();
      Cell left = parent; left.box[0].h = 0;
      auto before = child.ops;
      search.bound(left);
      auto one_child = child.ops - before;
      search.U = INFINITY;
      child.cap = child.ops + one_child;
      stopped = false;
      try { search.split_parent(0); } catch (const Interrupted &) { stopped = true; }
      assert(stopped && search.heap.size() == 1 && search.heap.top().box[0].l == -1 &&
             search.heap.top().box[0].h == 1 && search.lower() <= 0);
   }
   assert(child.storage->live == 0);
   budget = nullptr;
   // Perturbed 1-D radial counterexample: the stored distance can be q+p.
   // The exact kernel derivative in s is finite at zero. A first-order value
   // allowance covers negative p whenever the NATIVE contract proves s>=0.
   I a(2.23606797749979), b(1.66666666666667), A(1);
   I L = A * (abs(I(2) * b - square(a)) + b / I(2.718281828459045));
   L.h = up(L.h); // use a safe 1/e upper below
   L = A * (abs(I(2) * b - square(a)) + b * exp(I(-1))) / I(2);
   auto K = [&](I s) {
      I r = root(s);
      return (I(1) + a * r + b * s) * exp(-a * r);
   };
   double y = 1e-4, p = -9e-9;
   I q = square(I(y)), stored = q + I(p);
   assert(stored.l > 0);
   I difference = K(stored) - K(q);
   assert(abs(difference).h <= (L * I(std::abs(p))).h + 1e-13);
   bool negative_refused = false;
   try {
      K(I(-1e-10));
   } catch (const Refused &) {
      negative_refused = true;
   }
   assert(negative_refused);
   assert(Q(a.l) * Q(a.l) - 3 * Q(b.l) != 0); // rounded coefficients must stay literal
   // The radial Hessian enclosure remains finite on a cell containing a centre.
   Program radial;
   radial.d = 1;
   radial.root = 0;
   radial.nodes = {{LD_CONST, -1, -1, 0}};
   Function f(radial);
   f.radial = true;
   Atom atom;
   atom.weight = I(1);
   atom.a = a;
   atom.b = b;
   atom.C = a * (square(a) - I(3) * b);
   atom.D = square(a) * b;
   atom.metric[0][0] = I(1);
   SquareTerm term;
   term.weight = I(1);
   term.linear[0] = I(1);
   atom.squares.push_back(term);
   f.atoms.push_back(atom);
   std::array<I, 3> box{};
   box[0] = I(-1e-9, 1e-9);
   auto jet = f.eval(box, true);
   assert(jet.h[0][0].finite());
   std::cout << "certified lowdim: arithmetic and box checks passed\n";
}
