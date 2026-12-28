#include "serve/addresses.h"
#include <algorithm>
// this order matters
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>

namespace tridrake {

std::vector<std::string> network_addresses() {
    const ULONG flags = GAA_FLAG_INCLUDE_GATEWAYS | GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER;
    std::vector<char> room(16 << 10);
    ULONG bytes = (ULONG) room.size(), result;
    while ((result = GetAdaptersAddresses(AF_INET, flags, nullptr, (IP_ADAPTER_ADDRESSES*) room.data(), &bytes)) ==
           ERROR_BUFFER_OVERFLOW)
        room.resize(bytes);
    if (result != NO_ERROR) return {};
    std::vector<std::pair<ULONG, std::string>> found; // Windows' order of preference
    for (auto* a = (const IP_ADAPTER_ADDRESSES*) room.data(); a; a = a->Next) {
        // without a gateway it is a network inside this computer, such as that of virtual machines
        if (a->OperStatus != IfOperStatusUp || !a->FirstGatewayAddress) continue;
        for (auto* u = a->FirstUnicastAddress; u; u = u->Next) {
            char text[INET_ADDRSTRLEN];
            if (inet_ntop(AF_INET, &((const sockaddr_in*) u->Address.lpSockaddr)->sin_addr, text, sizeof text))
                found.push_back({a->Ipv4Metric, text});
        }
    }
    std::stable_sort(found.begin(), found.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<std::string> all;
    for (auto& [metric, text] : found) all.push_back(text);
    return all;
}

} // namespace tridrake
