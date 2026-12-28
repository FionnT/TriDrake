// Under which addresses other machines find this computer
#pragma once
#include <string>
#include <vector>

namespace tridrake {

std::vector<std::string> network_addresses(); // IPv4, of all connections that lead anywhere; the likeliest first

} // namespace tridrake
