#include "lowdim.h"
#include "interval.hpp"
#include <cstring>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <tuple>
#include <vector>
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif
namespace lowdim {
constexpr int DMAX = 3;
using Vec = std::array<I, DMAX>;
using Mat = std::array<std::array<I, DMAX>, DMAX>;
struct Jet {
   I f;
   Vec g{};
   Mat h{};
   bool smooth = true;
};
struct Polynomial {
   /* Exact polynomial, total degree at most two, in up to three inputs. */
   Q c = 0;
   std::array<Q, 3> l{};
   std::array<std::array<Q, 3>, 3> q{};
};
struct Program {
   Vector<LDNode> nodes;
   int d = 0, root = -1;
   Vector<I> original_bounds;
   Vector<int> free;
   Vector<I> box;
   Map<int, Polynomial> polycache;
   Map<int, bool> constantcache;
   Map<int, Q> constants;
   int put(int op, int a = -1, int b = -1, double value = 0) {
      tick();
      if (nodes.size() >= 50000)
         throw Refused();
      nodes.push_back({op, a, b, value});
      return int(nodes.size() - 1);
   }
   bool constant(int at) {
      if (constantcache.count(at))
         return constantcache[at];
      tick();
      const auto n = nodes.at(at);
      bool yes = n.op != LD_VAR;
      if (n.op != LD_CONST && n.op != LD_VAR)
         yes = constant(n.a) && (n.op != LD_ADD && n.op != LD_MUL && n.op != LD_DIV || constant(n.b));
      return constantcache[at] = yes;
   }
   Q exact(int at) {
      if (constants.count(at))
         return constants[at];
      tick();
      auto n = nodes.at(at);
      Q v;
      switch (n.op) {
      case LD_CONST:
         v = Q(n.value);
         break;
      case LD_ADD:
         v = exact(n.a) + exact(n.b);
         break;
      case LD_MUL:
         v = exact(n.a) * exact(n.b);
         break;
      case LD_DIV: {
         Q den = exact(n.b);
         if (den == 0)
            throw Refused();
         v = exact(n.a) / den;
         break;
      }
      case LD_POW: {
         if (std::abs(n.value) > 32)
            throw Refused();
         int k = int(n.value);
         if (n.value != k || std::abs(k) > 32)
            throw Refused();
         Q x = exact(n.a);
         v = 1;
         if (k < 0) {
            if (x == 0)
               throw Refused();
            x = 1 / x;
            k = -k;
         }
         for (int j = 0; j < k; ++j) {
            v *= x;
            if (budget)
               budget->charge(v);
         }
         break;
      }
      default:
         throw Refused();
      }
      if (budget)
         budget->charge(v);
      return constants[at] = v;
   }
   Polynomial poly(int at) {
      if (polycache.count(at))
         return polycache[at];
      tick();
      auto n = nodes.at(at);
      Polynomial p;
      if (n.op == LD_CONST)
         p.c = Q(n.value);
      else if (n.op == LD_VAR) {
         int j = int(n.value);
         if (j < 0 || j >= d)
            throw Refused();
         p.l[j] = 1;
      } else if (n.op == LD_ADD) {
         auto a = poly(n.a), b = poly(n.b);
         p.c = a.c + b.c;
         for (int i = 0; i < d; ++i) {
            p.l[i] = a.l[i] + b.l[i];
            for (int j = 0; j < d; ++j)
               p.q[i][j] = a.q[i][j] + b.q[i][j];
         }
      } else if (n.op == LD_MUL || (n.op == LD_POW && n.value == 2)) {
         auto a = poly(n.a), b = poly(n.op == LD_MUL ? n.b : n.a);
         bool aq = false, bq = false, al = false, bl = false;
         for (int i = 0; i < d; ++i) {
            al |= a.l[i] != 0;
            bl |= b.l[i] != 0;
            for (int j = 0; j < d; ++j) {
               aq |= a.q[i][j] != 0;
               bq |= b.q[i][j] != 0;
            }
         }
         if ((aq && (bq || bl)) || (bq && (aq || al)))
            throw Refused();
         p.c = a.c * b.c;
         for (int i = 0; i < d; ++i) {
            p.l[i] = a.l[i] * b.c + b.l[i] * a.c;
            for (int j = 0; j < d; ++j)
               p.q[i][j] = a.q[i][j] * b.c + b.q[i][j] * a.c + (a.l[i] * b.l[j] + a.l[j] * b.l[i]) / 2;
         }
      } else if (n.op == LD_DIV && constant(n.b)) {
         Q den = exact(n.b);
         if (den == 0)
            throw Refused();
         p = poly(n.a);
         p.c /= den;
         for (int i = 0; i < d; ++i) {
            p.l[i] /= den;
            for (int j = 0; j < d; ++j)
               p.q[i][j] /= den;
         }
      } else if (constant(at))
         p.c = exact(at);
      else
         throw Refused();
      if (budget) {
         budget->charge(p.c);
         for (int i = 0; i < d; ++i) {
            budget->charge(p.l[i]);
            for (int j = 0; j < d; ++j)
               budget->charge(p.q[i][j]);
         }
      }
      return polycache[at] = p;
   }
};
Jet plus(Jet a, Jet b, int d) {
   Jet z;
   z.f = a.f + b.f;
   z.smooth = a.smooth && b.smooth;
   for (int i = 0; i < d; ++i) {
      z.g[i] = a.g[i] + b.g[i];
      for (int j = 0; j < d; ++j)
         z.h[i][j] = a.h[i][j] + b.h[i][j];
   }
   return z;
}
Jet multiply(Jet a, Jet b, int d) {
   Jet z;
   z.f = a.f * b.f;
   z.smooth = a.smooth && b.smooth;
   for (int i = 0; i < d; ++i) {
      z.g[i] = a.g[i] * b.f + b.g[i] * a.f;
      for (int j = 0; j < d; ++j)
         z.h[i][j] = a.h[i][j] * b.f + b.h[i][j] * a.f + a.g[i] * b.g[j] + b.g[i] * a.g[j];
   }
   return z;
}
Jet unary(Jet a, I value, I first, I second, int d) {
   Jet z;
   z.f = value;
   z.smooth = a.smooth;
   for (int i = 0; i < d; ++i) {
      z.g[i] = first * a.g[i];
      for (int j = 0; j < d; ++j)
         z.h[i][j] = first * a.h[i][j] + second * a.g[i] * a.g[j];
   }
   return z;
}
Jet evaluate(const Program &p, const std::array<I, 3> &x, bool derivatives) {
   Vector<Jet> tape;
   tape.reserve(p.nodes.size());
   for (size_t k = 0; k < p.nodes.size(); ++k) {
      tick();
      auto n = p.nodes[k];
      Jet z, a, b;
      if (n.op != LD_CONST && n.op != LD_VAR)
         a = tape[n.a];
      if (n.op == LD_ADD || n.op == LD_MUL || n.op == LD_DIV)
         b = tape[n.b];
      int d = derivatives ? p.d : 0;
      switch (n.op) {
      case LD_CONST:
         z.f = I(n.value);
         break;
      case LD_VAR:
         z.f = x[int(n.value)];
         if (d)
            z.g[int(n.value)] = I(1);
         break;
      case LD_ADD:
         z = plus(a, b, d);
         break;
      case LD_MUL:
         z = multiply(a, b, d);
         break;
      case LD_DIV: {
         I inv = I(1) / b.f;
         b = unary(b, inv, -square(inv), I(2) * power(inv, 3), d);
         z = multiply(a, b, d);
         break;
      }
      case LD_POW: {
         if (std::abs(n.value) > 32)
            throw Refused();
         int e = int(n.value);
         if (n.value != e || std::abs(e) > 32)
            throw Refused();
         I f = power(a.f, e);
         if (e == 0)
            z.f = I(1);
         else if (e == 1)
            z = a;
         else
            z = unary(a, f, I(e) * power(a.f, e - 1), I(e * (e - 1)) * power(a.f, e - 2), d);
         break;
      }
      case LD_EXP: {
         I e = exp(a.f);
         z = unary(a, e, e, e, d);
         break;
      }
      case LD_LOG:
         z = unary(a, log(a.f), I(1) / a.f, -I(1) / square(a.f), d);
         break;
      case LD_SQRT: {
         I r = root(a.f);
         if (d && r.l == 0) {
            z.f = r;
            z.smooth = false;
         } else if (d)
            z = unary(a, r, I(.5) / r, -I(.25) / (a.f * r), d);
         else
            z.f = r;
         break;
      }
      case LD_ABS:
         if (a.f.l >= 0)
            z = a;
         else if (a.f.h <= 0) {
            Jet minus;
            minus.f = I(-1);
            z = multiply(a, minus, d);
         } else {
            z.f = abs(a.f);
            z.smooth = false;
         }
         break;
      case LD_TANH: {
         I t = tanh(a.f), first = I(1) - square(t);
         z = unary(a, t, first, -I(2) * t * first, d);
         break;
      }
      default:
         throw Refused();
      }
      if (!z.f.finite())
         throw Refused();
      tape.push_back(z);
   }
   Jet result = tape[p.root];
   return result;
}
/* A radial atom is an exact polynomial in r times exp(-a*r), r^2=q.
 * Identification uses exact polynomial coefficients, not approximate fitting. */
struct SquareTerm {
   I weight, constant;
   Vec linear{};
};
struct Atom {
   Vector<SquareTerm> squares;
   bool monotone = false;
   Polynomial q;
   I weight, a, b, C, D;
   Mat metric{};
   Vec linear{};
   I constant;
};
using RP = Map<std::pair<int, int>, Q>;
RP rpadd(RP a, const RP &b) {
   for (auto it = a.begin(); it != a.end();) {
      tick();
      if (it->second == 0)
         it = a.erase(it);
      else
         ++it;
   }
   for (auto &kv : b) {
      tick();
      if (kv.second == 0)
         continue;
      a[kv.first] += kv.second;
      if (a[kv.first] == 0)
         a.erase(kv.first);
   }
   return a;
}
RP rpmul(const RP &a, const RP &b) {
   RP z;
   for (auto &x : a)
      for (auto &y : b) {
         tick();
         auto key = std::make_pair(x.first.first + y.first.first, x.first.second + y.first.second);
         if (key.first > 2 || key.second > 1)
            throw Refused();
         z[key] += x.second * y.second;
      }
   for (auto it = z.begin(); it != z.end();)
      if (it->second == 0)
         it = z.erase(it);
      else
         ++it;
   return z;
}
bool equalpoly(const Polynomial &a, const Polynomial &b, int d) {
   if (a.c != b.c)
      return false;
   for (int i = 0; i < d; ++i) {
      if (a.l[i] != b.l[i])
         return false;
      for (int j = 0; j < d; ++j)
         if (a.q[i][j] != b.q[i][j])
            return false;
   }
   return true;
}
struct RadialCapture {
   Program &p;
   Polynomial radius;
   bool have_radius = false;
   Q rate = 0;
   RP read(int k) {
      tick();
      auto n = p.nodes[k];
      if (p.constant(k))
         return {{{0, 0}, p.exact(k)}};
      if (have_radius) {
         try {
            if (equalpoly(p.poly(k), radius, p.d))
               return {{{2, 0}, 1}};
         } catch (const Refused &) {
         }
      }
      if (n.op == LD_ADD)
         return rpadd(read(n.a), read(n.b));
      if (n.op == LD_MUL)
         return rpmul(read(n.a), read(n.b));
      if (n.op == LD_DIV && p.constant(n.b)) {
         Q v = p.exact(n.b);
         if (v == 0)
            throw Refused();
         RP z = read(n.a);
         for (auto &x : z)
            x.second /= v;
         return z;
      }
      if (n.op == LD_SQRT) {
         auto q = p.poly(n.a);
         if (have_radius && !equalpoly(q, radius, p.d))
            throw Refused();
         radius = q;
         have_radius = true;
         return {{{1, 0}, 1}};
      }
      if (n.op == LD_EXP) {
         RP r = read(n.a);
         if (r.size() != 1 || r.begin()->first != std::make_pair(1, 0) || r.begin()->second >= 0)
            throw Refused();
         Q a = -r.begin()->second;
         if (rate != 0 && rate != a)
            throw Refused();
         rate = a;
         return {{{0, 1}, 1}};
      }
      auto q = p.poly(k);
      if (!have_radius) {
         radius = q;
         have_radius = true;
      }
      if (!equalpoly(q, radius, p.d))
         throw Refused();
      return {{{2, 0}, 1}};
   }
};
Vector<SquareTerm> psd(const Polynomial &p, int d) {
   Vector<SquareTerm> squares;
   /* Nonnegative augmented quadratic proves q=||Wx+e||^2 for all x. */
   std::array<std::array<Q, 4>, 4> a{};
   for (int i = 0; i < d; ++i) {
      for (int j = 0; j < d; ++j)
         a[i][j] = p.q[i][j];
      a[i][d] = a[d][i] = p.l[i] / 2;
   }
   a[d][d] = p.c;
   for (int k = 0; k <= d; ++k) {
      tick();
      if (a[k][k] < 0)
         throw Refused();
      if (a[k][k] == 0) {
         for (int i = k + 1; i <= d; ++i)
            if (a[i][k] != 0)
               throw Refused();
         continue;
      }
      SquareTerm term;
      term.weight = rational(a[k][k]);
      if (k < d)
         term.linear[k] = I(1);
      else
         term.constant = I(1);
      for (int i = k + 1; i <= d; ++i) {
         I coefficient = rational(a[k][i] / a[k][k]);
         if (i < d)
            term.linear[i] = coefficient;
         else
            term.constant = coefficient;
      }
      squares.push_back(term);
      for (int i = k + 1; i <= d; ++i)
         for (int j = i; j <= d; ++j) {
            a[j][i] = a[i][j] = a[i][j] - a[i][k] * a[j][k] / a[k][k];
            if (budget)
               budget->charge(a[i][j]);
         }
   }
   return squares;
}
struct Function {
   Program &p;
   Vector<Atom> atoms;
   Polynomial affine;
   bool radial = false;
   I third;
   explicit Function(Program &p_) : p(p_) {}
   void terms(int k, Q scale = 1) {
      tick();
      auto n = p.nodes[k];
      if (n.op == LD_ADD) {
         terms(n.a, scale);
         terms(n.b, scale);
         return;
      }
      if (n.op == LD_MUL && (p.constant(n.a) || p.constant(n.b))) {
         int con = p.constant(n.a) ? n.a : n.b, other = con == n.a ? n.b : n.a;
         terms(other, scale * p.exact(con));
         return;
      }
      if (n.op == LD_DIV && p.constant(n.b)) {
         terms(n.a, scale / p.exact(n.b));
         return;
      }
      try {
         auto a = p.poly(k);
         for (int i = 0; i < p.d; ++i)
            for (int j = 0; j < p.d; ++j)
               if (a.q[i][j] != 0)
                  throw Refused();
         affine.c += scale * a.c;
         for (int i = 0; i < p.d; ++i)
            affine.l[i] += scale * a.l[i];
         return;
      } catch (const Refused &) {
      }
      RadialCapture cap{p};
      Vector<int> todo{k};
      Set<int> visited;
      while (!todo.empty()) {
         tick();
         int at = todo.back();
         todo.pop_back();
         if (!visited.insert(at).second)
            continue;
         auto node = p.nodes[at];
         if (node.op == LD_SQRT) {
            auto q = p.poly(node.a);
            if (cap.have_radius && !equalpoly(q, cap.radius, p.d))
               throw Refused();
            cap.radius = q;
            cap.have_radius = true;
         }
         if (node.op != LD_CONST && node.op != LD_VAR)
            todo.push_back(node.a);
         if (node.op == LD_ADD || node.op == LD_MUL || node.op == LD_DIV)
            todo.push_back(node.b);
      }
      RP r = cap.read(k);
      if (!cap.have_radius || cap.rate <= 0 || r.size() != 3 || !r.count({0, 1}) || !r.count({1, 1}) ||
          !r.count({2, 1}))
         throw Refused();
      Q A = r[{0, 1}], B = r[{1, 1}], K = r[{2, 1}];
      if (A == 0 || B != A * cap.rate || K / A < 0)
         throw Refused();
      Atom z;
      z.squares = psd(cap.radius, p.d);
      z.monotone = 2 * K / A - cap.rate * cap.rate <= 0;
      z.q = cap.radius;
      z.weight = rational(scale * A);
      z.a = rational(cap.rate);
      z.b = rational(K / A);
      z.C = rational(cap.rate * (cap.rate * cap.rate - 3 * K / A));
      z.D = rational(cap.rate * cap.rate * K / A);
      z.constant = rational(z.q.c);
      for (int i = 0; i < p.d; ++i) {
         z.linear[i] = rational(z.q.l[i] / 2);
         for (int j = 0; j < p.d; ++j)
            z.metric[i][j] = rational(z.q.q[i][j]);
      }
      I trace(0);
      for (int i = 0; i < p.d; ++i)
         trace = trace + z.metric[i][i];
      I base = power(z.a, 3) / I(3) + I(22) * z.a * abs(z.b - square(z.a) / I(3));
      third = third + abs(z.weight) * power(root(trace), 3) * base;
      atoms.push_back(z);
      if (atoms.size() > 2048)
         throw Refused();
   }
   void prepare() {
      try {
         terms(p.root);
         radial = !atoms.empty();
      } catch (const Refused &) {
         atoms.clear();
         radial = false;
      }
   }
   Jet eval(const std::array<I, 3> &x, bool derivatives) {
      if (!radial)
         return evaluate(p, x, derivatives);
      Jet z;
      z.f = rational(affine.c);
      for (int i = 0; i < p.d; ++i) {
         I c = rational(affine.l[i]);
         z.f = z.f + c * x[i];
         z.g[i] = c;
      }
      bool thin = true;
      for (int i = 0; i < p.d; ++i)
         thin &= x[i].l == x[i].h;
      for (const auto &a : atoms) {
         I q(0);
         Vec v = a.linear;
         for (const auto &term : a.squares) {
            I t = term.constant;
            for (int i = 0; i < p.d; ++i)
               t = t + term.linear[i] * x[i];
            q = q + term.weight * square(t);
         }
         for (int i = 0; i < p.d; ++i)
            for (int j = 0; j < p.d; ++j)
               v[i] = v[i] + a.metric[i][j] * x[j];
         /* PSD is proved on the exact coefficients, so intersecting with q>=0
          * is an identity, not a native bound-tolerance assumption. */
         q.l = std::max(0., q.l);
         q.h = std::max(0., q.h);
         I r = root(q), e = exp(-a.a * r);

         I value;
         if (a.monotone && !thin)
            value = I(0, 1);
         else
            value = (I(1) + a.a * r + a.b * q) * e;
         z.f = z.f + a.weight * value;
         if (!derivatives)
            continue;
         I P = (I(2) * a.b - square(a.a) - a.a * a.b * r) * e;
         for (int i = 0; i < p.d; ++i) {
            z.g[i] = z.g[i] + a.weight * P * v[i];
            for (int j = 0; j < p.d; ++j) {
               I cross = v[i] * v[j];
               I finite =
                   I(std::min((abs(v[i]) * root(a.metric[j][j])).h, (abs(v[j]) * root(a.metric[i][i])).h));
               I quotient(-finite.h, finite.h);
               if (r.l > 0) {
                  I div = cross / r;
                  quotient = I(std::max(div.l, quotient.l), std::min(div.h, quotient.h));
               }
               I h = P * a.metric[i][j] + e * (a.C * quotient + a.D * cross);
               z.h[i][j] = z.h[i][j] + a.weight * h;
            }
         }
      }
      return z;
   }
};
/* Verified face solves give a lower bound on the quadratic minimum. A face
 * whose stationary system is unresolved contributes its interval lower bound.
 * Thus singular/ill-conditioned faces cannot silently disappear. */
double quadratic_lower(const Vec &g, const Mat &H, const std::array<double, 3> &rho, int d) {
   double best = std::numeric_limits<double>::infinity();
   int count = 1;
   for (int i = 0; i < d; ++i)
      count *= 3;
   for (int mask = 0; mask < count; ++mask) {
      tick();
      int code = mask;
      Vector<int> free;
      Vec x{};
      for (int i = 0; i < d; ++i) {
         int state = code % 3;
         code /= 3;
         if (state == 0)
            free.push_back(i);
         else
            x[i] = I(state == 1 ? -rho[i] : rho[i]);
      }
      bool unresolved = false, feasible = true;
      int k = int(free.size());
      std::array<std::array<I, 4>, 3> a{};
      for (int i = 0; i < k; ++i) {
         int row = free[i];
         I rhs = -g[row];
         for (int j = 0; j < d; ++j)
            if (std::find(free.begin(), free.end(), j) == free.end())
               rhs = rhs - H[row][j] * x[j];
         for (int j = 0; j < k; ++j)
            a[i][j] = H[row][free[j]];
         a[i][k] = rhs;
      }
      for (int j = 0; j < k && !unresolved; ++j) {
         int pivot = -1;
         for (int i = j; i < k; ++i)
            if (a[i][j].l > 0 || a[i][j].h < 0) {
               pivot = i;
               break;
            }
         if (pivot < 0) {
            unresolved = true;
            break;
         }
         std::swap(a[j], a[pivot]);
         I div = a[j][j];
         for (int r = j + 1; r <= k; ++r)
            a[j][r] = a[j][r] / div;
         a[j][j] = I(1);
         for (int i = 0; i < k; ++i)
            if (i != j) {
               I factor = a[i][j];
               for (int r = j + 1; r <= k; ++r)
                  a[i][r] = a[i][r] - factor * a[j][r];
               a[i][j] = I(0);
            }
      }
      for (int i = 0; i < k; ++i) {
         int j = free[i];
         if (unresolved)
            x[j] = I(-rho[j], rho[j]);
         else {
            x[j] = a[i][k];
            if (x[j].h < -rho[j] || x[j].l > rho[j])
               feasible = false;
         }
      }
      if (!feasible)
         continue;
      I value(0);
      for (int i = 0; i < d; ++i) {
         value = value + g[i] * x[i];
         for (int j = 0; j < d; ++j)
            value = value + I(.5) * H[i][j] * (i == j ? square(x[i]) : x[i] * x[j]);
      }
      best = std::min(best, value.l);
   }
   return best;
}
struct Cell {
   std::array<I, 3> box{};
   double lower = 0;
   std::uint64_t serial = 0;
};
struct Earlier {
   bool operator()(const Cell &a, const Cell &b) const {
      return a.lower > b.lower || (a.lower == b.lower && a.serial > b.serial);
   }
};
struct Search {
   Program &p;
   Function f;
   double U = std::numeric_limits<double>::infinity();
   std::array<double, 3> best{};
   Vector<double> best_full;
   std::uint64_t cells = 0, serial = 0;
   struct Frontier : std::priority_queue<Cell, Vector<Cell>, Earlier> {
      void reserve_growth() {
         if (this->c.capacity() <= this->c.size())
            this->c.reserve(std::min<std::size_t>(65536, std::max<std::size_t>(2, 2 * this->c.capacity())));
      }
   } heap;
   explicit Search(Program &p_) : p(p_), f(p_), best_full(p_.original_bounds.size()) {}
   void remember(const std::array<double, 3> &point) {
      best = point;
      for (size_t i = 0; i < best_full.size(); ++i) {
         tick();
         best_full[i] = p.original_bounds[i].l;
      }
      for (int i = 0; i < p.d; ++i)
         best_full[p.free[i]] = point[i];
   }
   bool candidate(const std::array<double, 3> &point) {
      std::array<I, 3> x{};
      for (int i = 0; i < p.d; ++i) {
         if (point[i] < p.box[i].l || point[i] > p.box[i].h)
            return false;
         x[i] = I(point[i]);
      }
      auto v = f.eval(x, false);
      if (v.f.h < U) {
         U = v.f.h;
         remember(point);
         return true;
      }
      return false;
   }
   void split_parent(int coordinate) {
      // Allocation and both child proofs happen while the parent still covers
      // the whole cell. The subsequent pop/push commit cannot allocate.
      heap.reserve_growth();
      auto left = heap.top(), right = left;
      double mid = midpoint(left.box[coordinate]);
      left.box[coordinate].h = mid;
      right.box[coordinate].l = mid;
      left = bound(left);
      right = bound(right);
      heap.pop();
      if (left.lower < U)
         heap.push(left);
      if (right.lower < U)
         heap.push(right);
   }
   void polish() {
      auto point = best;
      for (int iteration = 0; iteration < 12; ++iteration) {
         std::array<I, 3> x{};
         for (int i = 0; i < p.d; ++i)
            x[i] = I(point[i]);
         auto jet = f.eval(x, true);
         if (!jet.smooth)
            return;
         double a[3][4]{};
         double low = 0;
         for (int i = 0; i < p.d; ++i) {
            double diag = midpoint(jet.h[i][i]), off = 0;
            for (int j = 0; j < p.d; ++j)
               if (i != j)
                  off += std::abs(midpoint(jet.h[i][j]));
            low = std::min(low, diag - off);
         }
         for (int i = 0; i < p.d; ++i) {
            for (int j = 0; j < p.d; ++j)
               a[i][j] = midpoint(jet.h[i][j]);
            a[i][i] += -low + 1e-10;
            a[i][p.d] = -midpoint(jet.g[i]);
         }
         bool solved = true;
         for (int j = 0; j < p.d; ++j) {
            int pivot = j;
            for (int i = j + 1; i < p.d; ++i)
               if (std::abs(a[i][j]) > std::abs(a[pivot][j]))
                  pivot = i;
            if (std::abs(a[pivot][j]) < 1e-30) {
               solved = false;
               break;
            }
            for (int r = j; r <= p.d; ++r)
               std::swap(a[j][r], a[pivot][r]);
            double div = a[j][j];
            for (int r = j; r <= p.d; ++r)
               a[j][r] /= div;
            for (int i = 0; i < p.d; ++i)
               if (i != j) {
                  double factor = a[i][j];
                  for (int r = j; r <= p.d; ++r)
                     a[i][r] -= factor * a[j][r];
               }
         }
         if (!solved)
            return;
         bool improvement = false;
         for (double scale = 1; scale >= 1. / 128; scale /= 2) {
            auto proposal = point;
            for (int i = 0; i < p.d; ++i)
               proposal[i] = std::clamp(point[i] + scale * a[i][p.d], p.box[i].l, p.box[i].h);
            if (candidate(proposal)) {
               point = proposal;
               improvement = true;
               break;
            }
         }
         if (!improvement)
            return;
      }
   }
   Cell bound(Cell c) {
      tick();
      ++cells;
      std::array<I, 3> center{};
      std::array<double, 3> point{}, rho{};
      for (int i = 0; i < p.d; ++i) {
         point[i] = midpoint(c.box[i]);
         center[i] = I(point[i]);
         rho[i] = up(std::max(point[i] - c.box[i].l, c.box[i].h - point[i]));
      }
      Jet at = f.eval(center, true);
      if (at.f.h < U) {
         U = at.f.h;
         remember(point);
      }
      Jet range = f.eval(c.box, true);
      double lower = range.f.l;
      bool allfinite = true;
      for (int i = 0; i < p.d; ++i) {
         allfinite &= at.g[i].finite() && range.g[i].finite();
         for (int j = 0; j < p.d; ++j)
            allfinite &= at.h[i][j].finite() && range.h[i][j].finite();
      }
      if (allfinite && range.smooth && at.smooth) {
         Vec g{};
         Mat H{};
         I eg(0), eh(0), ec(0), radius2(0), mv = at.f;
         bool finite = true;
         for (int i = 0; i < p.d; ++i) {
            finite &= range.g[i].finite();
            g[i] = I(midpoint(at.g[i]));
            eg = eg + I((at.g[i] - g[i]).mag()) * I(rho[i]);
            mv = mv - I(range.g[i].mag()) * I(rho[i]);
            for (int j = 0; j < p.d; ++j) {
               finite &= range.h[i][j].finite();
               H[i][j] = I(midpoint(at.h[i][j]) / 2 + midpoint(at.h[j][i]) / 2);
               eh = eh + I(.5) * I((range.h[i][j] - H[i][j]).mag()) * I(rho[i]) * I(rho[j]);
               ec = ec + I(.5) * I((at.h[i][j] - H[i][j]).mag()) * I(rho[i]) * I(rho[j]);
            }
         }
         if (f.radial) {
            for (int i = 0; i < p.d; ++i)
               radius2 = radius2 + square(I(rho[i]));
            I cubic = f.third * power(root(radius2), 3) / I(6) + ec;
            eh = I(0, std::min(eh.h, cubic.h));
         }
         if (finite) {
            double q = quadratic_lower(g, H, rho, p.d);
            I t = at.f + I(q) - eg - eh;
            lower = std::max({lower, t.l, mv.l});
         }
      }
      c.lower = std::max(c.lower, lower);
      bool hasbest = std::isfinite(U);
      for (int i = 0; i < p.d; ++i)
         hasbest &= c.box[i].l <= best[i] && best[i] <= c.box[i].h;
      if (hasbest && c.lower > U)
         throw std::logic_error("certificate bound crossing");
      c.serial = serial++;
      return c;
   }
   double lower() const { return heap.empty() ? U : std::min(U, heap.top().lower); }
};
void validate(const LDInput &in) {
   if (in.nvar < 0 || in.nvar > 4096 || in.nnode <= 0 || in.nnode > 50000 ||
       in.objective < 0 || in.objective >= in.nnode)
      throw Refused();
   if (!in.nodes || !in.lo || !in.hi || in.seconds <= 0 || !std::isfinite(in.seconds) ||
       !std::isfinite(in.absolute_gap) || !std::isfinite(in.relative_gap) || in.absolute_gap < 0 ||
       in.relative_gap < 0 || !std::isfinite(in.probe_seconds) || in.probe_seconds < 0)
      throw Refused();
   if (!std::numeric_limits<double>::is_iec559 || std::fegetround() != FE_TONEAREST)
      throw Refused();
#if defined(__SSE2__)
   if (_mm_getcsr() & ((1u << 15) | (1u << 6)))
      throw Refused();
#else
   throw Refused();
#endif
   for (int k = 0; k < in.nnode; ++k) {
      tick();
      auto n = in.nodes[k];
      if (n.op < LD_CONST || n.op > LD_TANH || !std::isfinite(n.value))
         throw Refused();
      if (n.op == LD_VAR) {
         if (n.value < 0 || n.value >= in.nvar || n.value != int(n.value))
            throw Refused();
      } else if (n.op != LD_CONST) {
         if (n.a < 0 || n.a >= k)
            throw Refused();
         if ((n.op == LD_ADD || n.op == LD_MUL || n.op == LD_DIV) && (n.b < 0 || n.b >= k))
            throw Refused();
      }
   }
}
/* Fold fixed inputs and preserve original/free coordinate identity. */
Program prepare(const LDInput &in) {
   validate(in);
   Vector<int> depth(in.nnode, 0);
   for (int at = 0; at < in.nnode; ++at) {
      tick();
      auto n = in.nodes[at];
      if (n.op != LD_CONST && n.op != LD_VAR) {
         depth[at] = 1 + depth[n.a];
         if (n.op == LD_ADD || n.op == LD_MUL || n.op == LD_DIV)
            depth[at] = std::max(depth[at], 1 + depth[n.b]);
         if (depth[at] > 128)
            throw Refused();
      }
   }
   Program p;
   Vector<int> freeindex(in.nvar, -1);
   for (int i = 0; i < in.nvar; ++i) {
      tick();
      if (!std::isfinite(in.lo[i]) || !std::isfinite(in.hi[i]) || in.lo[i] > in.hi[i])
         throw Refused();
      p.original_bounds.emplace_back(in.lo[i], in.hi[i]);
      if (in.lo[i] != in.hi[i]) {
         if (p.d >= 3)
            throw Refused();
         freeindex[i] = p.d++;
         p.free.push_back(i);
         p.box.emplace_back(in.lo[i], in.hi[i]);
      }
   }
   Map<std::tuple<int, int, int, std::uint64_t>, int> intern;
   Vector<int> ids(in.nnode, -1);
   auto copy = [&](auto &&self, int at) -> int {
      tick();
      if (ids[at] >= 0)
         return ids[at];
      auto n = in.nodes[at];
      if (n.op == LD_VAR) {
         int v = int(n.value);
         if (freeindex[v] < 0) {
            n.op = LD_CONST;
            n.value = in.lo[v];
         } else
            n.value = freeindex[v];
      } else if (n.op != LD_CONST)
         n.a = self(self, n.a);
      if (n.op == LD_ADD || n.op == LD_MUL || n.op == LD_DIV)
         n.b = self(self, n.b);
      if (n.op == LD_MUL && n.a == n.b) {
         n.op = LD_POW;
         n.b = -1;
         n.value = 2;
      }
      if ((n.op == LD_ADD || n.op == LD_MUL) && n.a > n.b)
         std::swap(n.a, n.b);
      std::uint64_t bits;
      std::memcpy(&bits, &n.value, sizeof bits);
      auto key = std::make_tuple(n.op, n.a, n.b, bits);
      auto it = intern.find(key);
      int result;
      if (it != intern.end())
         result = it->second;
      else {
         result = p.put(n.op, n.a, n.b, n.value);
         intern[key] = result;
      }
      return ids[at] = result;
   };
   p.root = copy(copy, in.objective);
   return p;
}
} // namespace lowdim
extern "C" const char *ld_version(void) { return "lowdim-2"; }
static int minimize_charged(const LDInput *input, LDOutput *output, std::uint64_t imported_operations) {
   using namespace lowdim;
   if (!input || !output)
      return LD_REFUSED;
   output->status = LD_REFUSED;
   output->lower = -std::numeric_limits<double>::infinity();
   output->upper = std::numeric_limits<double>::infinity();
   output->dimension = output->radial_terms = 0;
   output->operations = output->cells = 0;
   output->seconds = 0;
   Budget state;
   state.maximum = std::max(0., std::min(4., input->seconds / 15) - input->probe_seconds);
   state.initial = std::max(0., std::min(1., input->seconds / 60) - input->probe_seconds);
   state.ops = imported_operations;
   state.limit = std::min(std::max(0., .045 - input->probe_seconds), state.maximum);
   BudgetScope scope(&state);
   std::optional<Program> program;
   std::optional<Search> search;
   bool committed = false;
   std::optional<StorageReservation> caller_and_stack;
   try {
      if (!scope.old)
         caller_and_stack.emplace(32u << 20);
      // Cover bounded adapter storage and fixed-depth arithmetic stack as well
      // as all engine heap buffers counted by Allocator.
      tick(input->nvar > 0 ? unsigned(input->nvar) : 0);
      program.emplace(prepare(*input));
      auto &p = *program;
      search.emplace(p);
      auto &s = *search;
      Cell first;
      first.lower = -std::numeric_limits<double>::infinity();
      for (int i = 0; i < p.d; ++i)
         first.box[i] = p.box[i];
      auto initial_range = evaluate(p, first.box, false).f;
      first.lower = initial_range.l;
      first.serial = s.serial++;
      s.U = initial_range.h;
      for (int i = 0; i < p.d; ++i)
         s.best[i] = midpoint(first.box[i]);
      s.remember(s.best);
      s.heap.push(first);
      committed = true;
      bool hasexp = false, hasroot = false;
      for (const auto &node : p.nodes) {
         tick();
         hasexp |= node.op == LD_EXP;
         hasroot |= node.op == LD_SQRT;
      }
      // Only the radial-capable class receives the expensive action tranche.
      // Generic boxes still get the same certified probe and cheap closure.
      bool expensive = hasexp && hasroot;
      if (expensive)
         state.admit(first.lower > input->old_lower);
      if (first.lower > input->old_lower)
         s.f.prepare();
      auto initial_point = s.best;
      for (int i = 0; i < p.d; ++i)
         initial_point[i] = midpoint(first.box[i]);
      s.candidate(initial_point);
      Cell refined = s.bound(first);
      s.heap.pop();
      s.heap.push(refined);
      first = refined;
      if (expensive && std::isfinite(input->old_lower) && std::isfinite(s.U) &&
          first.lower - input->old_lower >= .1 * (s.U - input->old_lower))
         state.extend();
      double initial = first.lower, last_polish = std::numeric_limits<double>::infinity();
      int polishes = 0;
      for (;;) {
         tick();
         double lower = s.lower();
         I gap = I(s.U) - I(lower);
         double magnitude = lower <= 0 && s.U >= 0 ? 0 : std::min(std::abs(lower), std::abs(s.U));
         double target = std::max(input->absolute_gap, (I(input->relative_gap) * I(magnitude)).l);
         if (std::isfinite(s.U) && gap.h <= target) {
            output->status = LD_GAP;
            break;
         }
         if (s.heap.empty() || s.heap.size() >= 65536)
            break;
         if (polishes < 8 && s.U < last_polish - std::max(1e-7, .01 * (s.U - lower))) {
            ++polishes;
            s.polish();
            last_polish = s.U;
            continue;
         }
         if (expensive && std::isfinite(s.U) && lower - initial >= .1 * (s.U - initial))
            state.extend();
         auto parent = s.heap.top();
         if (parent.lower >= s.U) {
            s.heap.pop();
            continue;
         }
         int split = -1;
         double width = -1;
         for (int i = 0; i < p.d; ++i) {
            double mid = midpoint(parent.box[i]);
            if (mid <= parent.box[i].l || mid >= parent.box[i].h)
               continue;
            double w = (parent.box[i].h - parent.box[i].l) / (p.box[i].h - p.box[i].l);
            if (w > width) {
               width = w;
               split = i;
            }
         }
         if (split < 0)
            break;
         s.split_parent(split);
      }
   } catch (const Interrupted &) {
   } catch (const Refused &) {
   } catch (const std::exception &) {
      committed = false;
   }
   if (committed && search && program) {
      auto &s = *search;
      output->lower = s.lower();
      output->upper = s.U;
      output->dimension = program->d;
      output->radial_terms = int(s.f.atoms.size());
      output->cells = s.cells;
      if (std::isfinite(output->lower)) {
         if (output->status != LD_GAP)
            output->status = LD_BOUND;
         if (output->point && std::isfinite(s.U))
            std::copy(s.best_full.begin(), s.best_full.end(), output->point);
      } else
         output->status = LD_REFUSED;
   }
   search.reset();
   program.reset();
   caller_and_stack.reset();
   output->operations = state.ops;
   output->seconds = state.elapsed();
   return output->status;
}

extern "C" int ld_minimize(const LDInput *input, LDOutput *output) {
   return minimize_charged(input, output, 0);
}

namespace lowdim {
struct PackedImport {
   const LDPacked &p;
   Vector<LDNode> nodes;
   Vector<int> memo;
   Map<std::tuple<int, int, int, std::uint64_t>, int> intern;
   std::uint64_t references = 0;
   explicit PackedImport(const LDPacked &source) : p(source), memo(source.nnode, -1) {}
   int put(int op, int a = -1, int b = -1, double value = 0) {
      tick();
      if (nodes.size() >= 50000)
         throw Refused();
      if ((op == LD_ADD || op == LD_MUL) && a > b)
         std::swap(a, b);
      std::uint64_t bits;
      std::memcpy(&bits, &value, sizeof bits);
      auto key = std::make_tuple(op, a, b, bits);
      auto found = intern.find(key);
      if (found != intern.end())
         return found->second;
      int id = int(nodes.size());
      nodes.push_back({op, a, b, value});
      intern[key] = id;
      return id;
   }
   void edge(std::int64_t child, int parent) {
      tick();
      if (++references > 200000 || child < 0 || child >= parent)
         throw Refused();
   }
   int read(int at, int depth = 0) {
      tick();
      if (at < 0 || at >= p.nnode || depth > 128)
         throw Refused();
      if (memo[at] >= 0)
         return memo[at];
      int code = p.op[at], result;
      if (code == 1 || code == 2)
         result = put(code == 1 ? LD_CONST : LD_VAR, -1, -1, p.k[at]);
      else if (code == 3 || code == 4 || code == 10) {
         Vector<std::pair<int, int>> todo{{at, 1}};
         Vector<int> terms;
         while (!todo.empty()) {
            tick();
            auto item = todo.back();
            todo.pop_back();
            int j = item.first, sign = item.second, c = p.op[j];
            if (c == 3 || c == 4) {
               edge(p.a[j], j);
               edge(p.b[j], j);
               todo.push_back({int(p.a[j]), sign});
               todo.push_back({int(p.b[j]), c == 3 ? sign : -sign});
            } else if (c == 10) {
               if (!p.ptr)
                  throw Refused();
               std::int64_t lo = p.ptr[j], hi = p.ptr[j + 1];
               if (lo < 0 || hi < lo || hi > p.narg || (hi > lo && !p.args))
                  throw Refused();
               for (auto k = lo; k < hi; ++k) {
                  edge(p.args[k], j);
                  todo.push_back({int(p.args[k]), sign});
               }
            } else {
               int child = read(j, depth + 1);
               if (sign < 0)
                  child = put(LD_MUL, put(LD_CONST, -1, -1, -1), child);
               terms.push_back(child);
               if (terms.size() > 50000)
                  throw Refused();
            }
         }
         if (terms.empty())
            terms.push_back(put(LD_CONST, -1, -1, 0));
         while (terms.size() > 1) {
            Vector<int> next;
            next.reserve((terms.size() + 1) / 2);
            for (size_t i = 0; i < terms.size(); i += 2) {
               tick();
               next.push_back(i + 1 == terms.size() ? terms[i] : put(LD_ADD, terms[i], terms[i + 1]));
            }
            terms.swap(next);
         }
         result = terms[0];
      } else {
         edge(p.a[at], at);
         int a = read(int(p.a[at]), depth + 1);
         if (code == 5 || code == 6) {
            edge(p.b[at], at);
            result = put(code == 5 ? LD_MUL : LD_DIV, a, read(int(p.b[at]), depth + 1));
         } else if (code == 7) {
            edge(p.b[at], at);
            if (p.op[p.b[at]] != 1)
               throw Refused();
            double power = p.k[p.b[at]];
            result = put(power == .5 ? LD_SQRT : LD_POW, a, -1, power == .5 ? 0 : power);
         } else if (code == 8)
            result = put(LD_MUL, put(LD_CONST, -1, -1, -1), a);
         else {
            int op = code == 9 || code == 34 ? LD_ABS
                     : code == 20            ? LD_EXP
                     : code == 21            ? LD_LOG
                     : code == 24            ? LD_SQRT
                     : code == 33            ? LD_TANH
                                             : -1;
            if (op < 0)
               throw Refused();
            result = put(op, a);
         }
      }
      return memo[at] = result;
   }
};
} // namespace lowdim
extern "C" int ld_minimize_packed(const LDPacked *packed, const LDInput *base, LDOutput *output) {
   using namespace lowdim;
   if (!packed || !base || !output)
      return LD_REFUSED;
   auto start = Budget::Clock::now();
   output->status = LD_REFUSED;
   output->lower = -INFINITY;
   output->upper = INFINITY;
   output->dimension = output->radial_terms = 0;
   output->operations = output->cells = 0;
   output->seconds = 0;
   Budget state;
   state.limit = std::max(0., .045 - base->probe_seconds);
   BudgetScope scope(&state);
   std::optional<StorageReservation> caller_and_stack;
   try {
      if (!scope.old)
         caller_and_stack.emplace(32u << 20);
      if (packed->nnode < 1 || packed->nnode > 50000 || packed->narg < 0 || packed->narg > 200000 ||
          packed->root < 0 || packed->root >= packed->nnode || !packed->op || !packed->a || !packed->b ||
          !packed->k || !(base->seconds > 0) || !std::isfinite(base->seconds) ||
          !std::isfinite(base->probe_seconds) || base->probe_seconds < 0)
         throw Refused();
      PackedImport program(*packed);
      int root = program.read(packed->root);
      if (base->objective == -1)
         root = program.put(LD_MUL, program.put(LD_CONST, -1, -1, -1), root);
      else if (base->objective != 1)
         throw Refused();
      LDInput input = *base;
      input.nodes = program.nodes.data();
      input.nnode = int(program.nodes.size());
      input.objective = root;
      input.probe_seconds = base->probe_seconds + state.elapsed();
      minimize_charged(&input, output, state.ops);
   } catch (const Refused &) {
   } catch (const Interrupted &) {
   } catch (const std::exception &) {
   }
   caller_and_stack.reset();
   output->operations = std::max<unsigned long long>(output->operations, state.ops);
   output->seconds = std::chrono::duration<double>(Budget::Clock::now() - start).count();
   return output->status;
}
