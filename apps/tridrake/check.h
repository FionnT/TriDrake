// tridrake --check: does this computer compute correctly, and how fast? For laptops that nobody has tried yet. It prints a report without personal data:
// no names of people, folders or files.
#pragma once
#include "run/host.h"
#include "run/tokenizer.h"
#include <atomic>

namespace tridrake {

// 0: all is well. o: as the host was opened. asked: who was to read before TriDrake went on without an NPU that does not work. planned: who was left
// after the rules for the memory.
int check(Host& host, const Tokenizer& tok, const HostOptions& o, const std::atomic<bool>& stop,
          HostOptions::Read asked, HostOptions::Read planned);

} // namespace tridrake
