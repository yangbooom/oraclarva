#include "mobile_alloc_profile.hpp"
#include <cstdlib>
#include <new>

void* operator new(std::size_t n) {
  if (void* ptr=std::malloc(n ? n : 1)) {
    ++oraclarva::allocations.calls;
    oraclarva::allocations.bytes+=n;
    return ptr;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t) noexcept { std::free(p); }
