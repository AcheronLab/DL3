#include <cassert>
#include <cstring>

#include <drone3d/version.hpp>

int main() {
    assert(std::strcmp(drone3d::kNativeFoundationVersion, "0.1.0") == 0);
    assert(drone3d::kNativeFoundationMajor == 0);
    assert(drone3d::kNativeFoundationMinor == 1);
    assert(drone3d::kNativeFoundationPatch == 0);
    return 0;
}
