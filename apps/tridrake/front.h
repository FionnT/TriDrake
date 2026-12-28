// The program in two processes, so that closing it is always safe.
//
// Windows ends a program five seconds after its window was closed, and at once in Task Manager. If that hits the NPU's driver while it takes or gives back
// memory, the NPU can stay unusable until Windows restarts. So the process that the user sees only passes on texts and Ctrl+C. A second one without a
// window holds the model. When the first one is gone, for whatever reason, the second one stops and gives everything back in peace.
#pragma once
#include <string>

namespace tridrake {

// In the first process: starts this program again and stays until that has nothing more to say. Returns its result, or -1 if it could not be
// started; then this process has to do the work, but without the NPU. npu: the second one uses it. If it is stuck and ends the second process before
// anything was said, that is started once more with TRIDRAKE_NO_NPU=1. For tests: TRIDRAKE_TEST_NO_SECOND=1 is as if Windows did not start it.
int stay_in_front(bool npu);

// What the second process needs. In a program that runs alone, here() is false and the others do nothing.
namespace behind {
bool here();

// The first process passes on CTRL_C_EVENT and CTRL_BREAK_EVENT. CTRL_CLOSE_EVENT: it is gone.
void listen(void (*on_event)(unsigned long event));

bool window(int descriptor); // 0, 1 or 2 (stderr): does the text come from or go to the window?
void ask_for_line();         // the window may read one from the keyboard; it arrives at standard input

// If an earlier program is still giving back the memory of the NPU, waits for that.
void wait_for_the_last_one();

void done(
    int result); // Everything is said. From a window the user can go on now, while this process gives back its memory.
} // namespace behind

} // namespace tridrake
