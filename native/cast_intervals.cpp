// Diagnostic replay only. No motor network or body is attached.
#include "mobile_cast.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::vector<unsigned char> input(120000), output(input.size());
  while (std::cin.read(reinterpret_cast<char*>(input.data()),input.size())) {
    oraclarva::MobileCast circuit(argv[1]);
    for (std::size_t i=0; i<input.size(); ++i) {
      const auto frame = circuit.Begin({0,0,input[i]});
      output[i] = frame.cast[0] || frame.cast[1];
      circuit.End({});
    }
    std::cout.write(reinterpret_cast<const char*>(output.data()),output.size());
  }
  return std::cin.gcount() == 0 && std::cout.good() ? 0 : 1;
}
