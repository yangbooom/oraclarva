#pragma once
#include "research_record.hpp"
#include "mobile_touch.hpp"
#include "mobile_continuous.hpp"
#include <memory>

namespace {
constexpr int kSides = 16;
constexpr int kNodes = oraclarva::MobileMujoco::kNodes;
constexpr int kFloats = (kNodes*kSides+2)*7;

struct ResearchState : ResearchRecord {
  explicit ResearchState(const std::string& path, bool odor_b = false) : loop(path, odor_b) {}
  oraclarva::ResearchLoop loop;
  double gradient = 0.;
  std::unique_ptr<oraclarva::MobileTouch> touch;
  std::unique_ptr<oraclarva::MobileContinuous> continuous;
  std::array<float,kFloats> mesh{};
  void Read() {
    const auto& body = loop.body();
    const auto xyz = body.PositionsMeters();
    const auto activation = body.NodeActivation();
    RecordOdor(body, gradient, continuous != nullptr);
    for (int j=0; j<39; ++j) state[30+j] = xyz[j]*1e6;
    struct RingSinCos {
      double y[kSides], z[kSides];
      RingSinCos() {
        for (int side=0; side<kSides; ++side) {
          const double angle = side * (6.283185307179586 / kSides);
          y[side] = std::cos(angle);
          z[side] = std::sin(angle);
        }
      }
    };
    static const RingSinCos kRing;
    for (int n=0; n<kNodes; ++n) {
      const auto* r = body.NodeRotation(n);
      const auto* radii = body.PadSizeMm(n);
      for (int side=0; side<kSides; ++side) {
        const double y = kRing.y[side], z = kRing.z[side];
        const double ny = y/radii[1], nz = z/radii[2];
        const double length = std::hypot(ny,nz);
        const int base = (n*kSides+side)*7;
        for (int axis=0; axis<3; ++axis) {
          const double lateral = r[3*axis+1], vertical = r[3*axis+2];
          mesh[base+axis] = xyz[3*n+axis]*1e6 +
              (lateral*y*radii[1]+vertical*z*radii[2])*1e3;
          mesh[base+3+axis] = (lateral*ny+vertical*nz)/length;
        }
        mesh[base+6] = activation[n];
      }
      if (n==0 || n==kNodes-1) {
        const int base = (kNodes*kSides + (n>0))*7;
        for (int axis=0; axis<3; ++axis) {
          const double tangent = (n ? 1. : -1.) * r[3*axis];
          mesh[base+axis] = xyz[3*n+axis]*1e6 + tangent*radii[0]*1e3;
          mesh[base+3+axis] = tangent;
        }
        mesh[base+6] = activation[n];
      }
    }
  }
};

}  // namespace
