// Tiny homemade test helpers (no framework). Each test_*.cpp is one ctest executable:
//   int main() { ...CHECK(...)...; return TEST_RESULT(); }
#pragma once
#include <cmath>
#include <cstdio>
#include <exception>

namespace lenia_test {
inline int& failures() {
  static int f = 0;
  return f;
}
inline int& checks() {
  static int c = 0;
  return c;
}
}  // namespace lenia_test

#define CHECK(cond)                                                              \
  do {                                                                           \
    ++lenia_test::checks();                                                      \
    if (!(cond)) {                                                               \
      ++lenia_test::failures();                                                  \
      std::printf("FAIL %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);         \
    }                                                                            \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                                          \
  do {                                                                                                 \
    ++lenia_test::checks();                                                                            \
    double _a = static_cast<double>(a), _b = static_cast<double>(b);                                   \
    if (!(std::fabs(_a - _b) <= (tol))) {                                                              \
      ++lenia_test::failures();                                                                        \
      std::printf("FAIL %s:%d: CHECK_NEAR(%s, %s, %s): %.17g vs %.17g\n", __FILE__, __LINE__, #a, #b, \
                  #tol, _a, _b);                                                                       \
    }                                                                                                  \
  } while (0)

// CHECK_THROWS(expr): expr must throw any std::exception.
#define CHECK_THROWS(expr)                                                       \
  do {                                                                           \
    ++lenia_test::checks();                                                      \
    bool _thrown = false;                                                        \
    try {                                                                        \
      (void)(expr);                                                              \
    } catch (const std::exception&) {                                            \
      _thrown = true;                                                            \
    }                                                                            \
    if (!_thrown) {                                                              \
      ++lenia_test::failures();                                                  \
      std::printf("FAIL %s:%d: CHECK_THROWS(%s)\n", __FILE__, __LINE__, #expr);  \
    }                                                                            \
  } while (0)

#define TEST_RESULT()                                                                           \
  (std::printf("%s: %d checks, %d failures\n", __FILE__, lenia_test::checks(),                  \
               lenia_test::failures()),                                                         \
   lenia_test::failures() == 0 ? 0 : 1)
