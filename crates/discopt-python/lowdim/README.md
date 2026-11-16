This solver owns and compiles the certified box engine. The C ABI accepts
an exact-real scalar tape over a box with at most three nonfixed coordinates.
It folds fixed variables, preserves original coordinate identity, and supplies
a complete-cover lower bound and a certified upper point enclosure. Native
publication remains the adapter's responsibility.

Arithmetic requires IEEE binary64, nearest rounding and gradual underflow;
entry refuses otherwise. Exp/log use proved series, and Boost rational
arithmetic and its limb storage use the same budget as the box search.

All engine containers use an accounting allocator. It reserves work and live
bytes before allocation, includes capacity growth overlap and per-allocation
overhead, and releases bytes on deallocation. A conservative 32 MiB reservation
covers bounded caller storage and fixed-depth arithmetic stack. Total reserved
private storage is capped at 64 MiB during the probe and 128 MiB after admission.
The parent frontier cell remains installed until both children and capacity for
their commit are ready.

Boost headers and a C++17 compiler are normal build dependencies. Set
BOOST_INCLUDEDIR when Boost is outside the compiler's default include path.
Run tests/check.sh with LOWDIM_TEST_BUILD naming a scratch output directory.
