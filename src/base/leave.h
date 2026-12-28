// Ending the program before its normal end. While the NPU's driver takes over memory or gives it back, the process must not end: the NPU can then stay
// unusable until Windows restarts. So whoever opens the NPU says here what has to happen first, and whatever gives up calls leave() and not exit().
#pragma once
#include <functional>

namespace tridrake {

// While this exists, leave() calls `first` before the program ends, once and on a thread of its own. There is at most one at a time.
class BeforeLeaving {
public:
    explicit BeforeLeaving(std::function<void()> first);
    ~BeforeLeaving(); // if the program is being left, this does not return: `first` still works with what would be destroyed next
    BeforeLeaving(const BeforeLeaving&) = delete;
    BeforeLeaving& operator=(const BeforeLeaving&) = delete;
};

// Ends the program after that. For errors from which nothing can go on, on any thread.
[[noreturn]] void leave(int code);

// the thread that has called leave(), as Windows numbers it; 0: nobody. It waits, so nobody must wait for it.
unsigned long leaving_thread();

// for tests: leaves here if TRIDRAKE_TEST_LEAVE is the name of this place
void leave_if_asked(const char* place);

// the part of leave() before the end, for tests: false if it took longer than `seconds`
bool clear_up(double seconds);

// Another program may ask this one to end, with the event "Local\TriDrake stop <process id>": scripts/guard.ps1 does it when memory or time runs out.
// `then` runs on a thread of its own.
void listen_for_stop(std::function<void()> then);

} // namespace tridrake
