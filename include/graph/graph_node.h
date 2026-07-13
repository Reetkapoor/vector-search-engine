#pragma once
#include <vector>

struct GraphNode{
    int id;
    std::vector<int> neighbors; //stored by id
};