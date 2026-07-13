#pragma once
#include <vector>

namespace Distance
{
    float l2(
        const std::vector<float>& a,
        const std::vector<float>& b);

    float cosine(
        const std::vector<float>& a,
        const std::vector<float>& b);
}