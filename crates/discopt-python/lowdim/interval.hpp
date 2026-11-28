#ifndef MINLP_LOWDIM_INTERVAL_HPP
#define MINLP_LOWDIM_INTERVAL_HPP
#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include <memory>
#include <new>
#include <type_traits>
#include <stdexcept>
namespace lowdim {
struct Refused {};
struct Interrupted {};
struct Storage {
   static constexpr std::size_t probe_limit = 64u << 20, refinement_limit = 128u << 20;
   std::size_t limit = probe_limit, live = 0, peak = 0;
   void reserve(std::size_t bytes) {
      if (live > limit || bytes > limit - live)
         throw Interrupted();
      live += bytes;
      peak = std::max(peak, live);
   }
   void release(std::size_t bytes) noexcept { live -= bytes; }
};
struct Budget {
   using Clock = std::chrono::steady_clock;
   Clock::time_point start = Clock::now();
   double limit = .05, maximum = 4, initial = 1;
   Storage owned_storage;
   Storage *storage = &owned_storage;
   std::uint64_t ops = 0, exact = 0, nextcheck = 0, cap = 400000;
   double elapsed() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
   void tick(std::uint64_t n = 1) {
      if (n > cap - std::min(ops, cap))
         throw Interrupted();
      ops += n;
      if (ops >= nextcheck) {
         nextcheck = ops + 64;
         if (elapsed() >= limit)
            throw Interrupted();
      }
   }
   void admit(bool useful) {
      if (!useful)
         return;
      limit = std::min(maximum, initial);
      cap = 320000000;
      storage->limit = Storage::refinement_limit;
   }
   void extend() { limit = maximum; }
   template <class Rational> void charge(const Rational &q) {
      auto n = numerator(q), d = denominator(q);
      auto bits = [](auto x) {
         if (x < 0)
            x = -x;
         return x == 0 ? 1u : boost::multiprecision::msb(x) + 1;
      };
      unsigned b = std::max(bits(n), bits(d));
      if (b > 4096)
         throw Refused();
      unsigned limbs = (b + 63) / 64;
      exact += 1 + limbs;
      if (exact > 500000)
         throw Interrupted();
      tick(1 + limbs * limbs);
   }
};
inline thread_local Budget *budget = nullptr;
/* Account requested capacity, conservative allocation overhead and overlapping
 * old/new buffers before calling the allocator. Deallocation uses the original
 * storage owner, even while a nested work budget is active. */
template <class T> struct Allocator {
   using value_type = T;
   using propagate_on_container_move_assignment = std::true_type;
   using propagate_on_container_swap = std::true_type;
   Storage *owner = budget ? budget->storage : nullptr;
   Allocator() noexcept = default;
   template <class U> Allocator(const Allocator<U> &a) noexcept : owner(a.owner) {}
   T *allocate(std::size_t n) {
      if (n > (std::numeric_limits<std::size_t>::max() - 64) / sizeof(T))
         throw Interrupted();
      if (budget)
         budget->tick(n + 1);
      const auto bytes = n * sizeof(T) + 64;
      if (owner)
         owner->reserve(bytes);
      try {
         return static_cast<T *>(::operator new(n * sizeof(T)));
      } catch (...) {
         if (owner)
            owner->release(bytes);
         throw;
      }
   }
   void deallocate(T *p, std::size_t n) noexcept {
      ::operator delete(p);
      if (owner)
         owner->release(n * sizeof(T) + 64);
   }
   template <class U> bool operator==(const Allocator<U> &a) const noexcept { return owner == a.owner; }
   template <class U> bool operator!=(const Allocator<U> &a) const noexcept { return !(*this == a); }
};
template <class T> using Vector = std::vector<T, Allocator<T>>;
template <class K, class V> using Map = std::map<K, V, std::less<K>, Allocator<std::pair<const K, V>>>;
template <class T> using Set = std::set<T, std::less<T>, Allocator<T>>;
using IntegerBackend = boost::multiprecision::cpp_int_backend<0, 0,
   boost::multiprecision::signed_magnitude, boost::multiprecision::unchecked,
   Allocator<boost::multiprecision::limb_type>>;
using Q = boost::multiprecision::number<boost::multiprecision::rational_adaptor<IntegerBackend>>;
struct StorageReservation {
   Storage *owner;
   std::size_t bytes;
   explicit StorageReservation(std::size_t n) : owner(budget ? budget->storage : nullptr), bytes(n) {
      if (budget)
         budget->tick();
      if (owner)
         owner->reserve(bytes);
   }
   ~StorageReservation() { if (owner) owner->release(bytes); }
   StorageReservation(const StorageReservation &) = delete;
   StorageReservation &operator=(const StorageReservation &) = delete;
};
struct BudgetScope {
   Budget *old;
   explicit BudgetScope(Budget *b) : old(budget) {
      if (old)
         b->storage = old->storage;
      budget = b;
   }
   ~BudgetScope() { budget = old; }
};

inline void tick(unsigned n = 1) {
   if (budget)
      budget->tick(n);
}
inline double down(double x) { return std::nextafter(x, -std::numeric_limits<double>::infinity()); }
inline double up(double x) { return std::nextafter(x, std::numeric_limits<double>::infinity()); }
struct I {
   double l = 0, h = 0;
   I() = default;
   I(double x) : l(x), h(x) {
      if (std::isnan(x))
         throw Refused();
   }
   I(double a, double b) : l(a), h(b) {
      if (std::isnan(a) || std::isnan(b) || a > b)
         throw Refused();
   }
   bool finite() const { return std::isfinite(l) && std::isfinite(h); }
   double mag() const { return std::max(std::abs(l), std::abs(h)); }
};
inline I rational(const Q &q) {
   if (budget)
      budget->charge(q);
   double x = q.convert_to<double>();
   if (!std::isfinite(x))
      throw Refused();
   double l = x, h = x;
   // Do not assume Boost's rational-to-double conversion is correctly rounded.
   // Exact comparisons, including every subsequent neighbour, establish both
   // endpoints. A poor conversion refuses rather than using an empirical ULP pad.
   for (int j = 0; Q(l) > q; ++j) {
      if (j == 16)
         throw Refused();
      tick();
      l = down(l);
      if (!std::isfinite(l))
         throw Refused();
   }
   for (int j = 0; Q(h) < q; ++j) {
      if (j == 16)
         throw Refused();
      tick();
      h = up(h);
      if (!std::isfinite(h))
         throw Refused();
   }
   return I(l, h);
}
inline I operator-(I a) { return I(-a.h, -a.l); }
inline I operator+(I a, I b) {
   tick();
   if (a.l == 0 && a.h == 0)
      return b;
   if (b.l == 0 && b.h == 0)
      return a;
   double l = down(a.l + b.l), h = up(a.h + b.h);
   if (a.l >= 0 && b.l >= 0)
      l = std::max(0., l);
   if (a.h <= 0 && b.h <= 0)
      h = std::min(0., h);
   return I(l, h);
}
inline I operator-(I a, I b) { return a + -b; }
inline I operator*(I a, I b) {
   tick(2);
   if ((a.l == 0 && a.h == 0) || (b.l == 0 && b.h == 0))
      return I(0);
   std::array<double, 4> z = {a.l * b.l, a.l * b.h, a.h * b.l, a.h * b.h};
   for (double v : z)
      if (std::isnan(v))
         throw Refused();
   double l = down(*std::min_element(z.begin(), z.end())), h = up(*std::max_element(z.begin(), z.end()));
   if ((a.l >= 0 && b.l >= 0) || (a.h <= 0 && b.h <= 0))
      l = std::max(0., l);
   if ((a.l >= 0 && b.h <= 0) || (a.h <= 0 && b.l >= 0))
      h = std::min(0., h);
   return I(l, h);
}
inline I operator/(I a, I b) {
   tick(4);
   if (b.l <= 0 && b.h >= 0)
      throw Refused();
   return a * I(down(1 / b.h), up(1 / b.l));
}
inline I hull(I a, I b) { return I(std::min(a.l, b.l), std::max(a.h, b.h)); }
inline I square(I a) {
   tick(2);
   if (a.l == 0 && a.h == 0)
      return I(0);
   double l = a.l <= 0 && a.h >= 0 ? 0 : std::max(0., down(std::min(a.l * a.l, a.h * a.h)));
   return I(l, up(std::max(a.l * a.l, a.h * a.h)));
}
inline I power(I a, int n) {
   if (n < 0)
      return I(1) / power(a, -n);
   if (n == 0)
      return I(1);
   if (n == 2)
      return square(a);
   I y(1);
   while (n) {
      if (n & 1)
         y = y * a;
      n >>= 1;
      if (n)
         a = a * a;
   }
   return y;
}
/* IEEE 754 square root, with outward endpoint neighbours. Entry validates
 * IEEE binary64, nearest rounding and gradual underflow. No transcendental
 * library accuracy is assumed by the exp/log enclosures below. */
inline I root(I a) {
   tick(10);
   if (a.l == 0 && a.h == 0)
      return I(0);
   if (a.l < 0)
      throw Refused();
   return I(a.l == 0 ? 0 : std::max(0., down(std::sqrt(a.l))), up(std::sqrt(a.h)));
}
inline I exp_point(double x) {
   if (!std::isfinite(x) || std::abs(x) > 2048)
      throw Refused();
   int k = 0;
   while (std::ldexp(std::abs(x), -k) > .125)
      ++k;
   /* 18! < 2^53, so every factorial in this table is an exact double.
    * Neighbouring quotients enclose 1/j!. Horner evaluation uses 18 multiplies
    * and additions. The uniform tail 2*(1/8)^19/19! is below 2^-112. */
   if (x == 0)
      return I(1);
   static const std::array<I, 19> coefficients = []() {
      std::array<I, 19> c{};
      double fact = 1;
      c[0] = c[1] = I(1);
      for (int j = 2; j <= 18; ++j) {
         fact *= j;
         double v = 1 / fact;
         c[j] = I(down(v), up(v));
      }
      return c;
   }();
   tick(20 + k);
   I t(std::ldexp(x, -k)), y = coefficients[18];
   for (int j = 17; j >= 0; --j)
      y = y * t + coefficients[j];
   double tail = std::ldexp(1., -112);
   y = I(std::max(0., down(y.l - tail)), up(y.h + tail));
   for (int j = 0; j < k; ++j)
      y = square(y);
   return y;
}
inline I exp(I a) {
   I l = exp_point(a.l), h = exp_point(a.h);
   return I(l.l, h.h);
}
inline I log_mantissa(I m) {
   I z = (m - I(1)) / (m + I(1));
   z.l = std::max(0., z.l);
   I z2 = square(z), term = z, total = z;
   for (int j = 1; j <= 32; ++j) {
      term = term * z2;
      total = total + term / I(2 * j + 1);
   }
   I tail = I(2) * power(I(z.h), 67) / (I(67) * (I(1) - square(I(z.h))));
   I v = I(2) * total;
   return I(v.l, up(v.h + tail.h));
}
inline I log_point(double x) {
   if (!(x > 0) || !std::isfinite(x))
      throw Refused();
   int k;
   double m = std::frexp(x, &k) * 2;
   --k;
   I v = log_mantissa(I(m));
   return v + I(k) * log_mantissa(I(2));
}
inline I log(I a) {
   I l = log_point(a.l), h = log_point(a.h);
   return I(l.l, h.h);
}
inline I abs(I a) { return I(a.l <= 0 && a.h >= 0 ? 0 : std::min(std::abs(a.l), std::abs(a.h)), a.mag()); }
inline I tanh_point(double x) {
   if (x >= 20)
      return I(1 - std::ldexp(1., -53), 1);
   if (x <= -20)
      return I(-1, -1 + std::ldexp(1., -53));
   I e = exp_point(2 * x);
   return (e - I(1)) / (e + I(1));
}
inline I tanh(I a) {
   I l = tanh_point(a.l), h = tanh_point(a.h);
   return I(l.l, h.h);
}
inline double midpoint(I a) { return std::min(a.h, std::max(a.l, a.l / 2 + a.h / 2)); }
} // namespace lowdim
#endif
