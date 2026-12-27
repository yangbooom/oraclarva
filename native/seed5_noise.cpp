// Host only. Stop at the first cast or the end of the archived common prefix.
#include "mobile_cast.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int n = std::stoi(argv[2]);
  if (n <= 0 || n > 20000) return 3;
  oraclarva::MobileCast detector(argv[1]);
  for (int t = 0; t < n; ++t) {
    oraclarva::MobileCast::Counts input{};
    if (!std::cin.read(reinterpret_cast<char*>(input.data()), sizeof(input))) return 4;
    const auto frame = detector.Begin(input);
    const int sides = frame.cast[0] + 2 * frame.cast[1];
    if (sides) {
      std::cout << t << ' ' << sides << '\n';
      return 0;
    }
    detector.End({});
  }
  std::cout << "-1 0\n";
}
