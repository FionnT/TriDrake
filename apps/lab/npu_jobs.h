// Jobs that need the NPU; they share one load of the model
#pragma once
#include "common.h"

namespace tridrake::lab {

int npu_state(NpuBench b, const std::string& names);
int npu_nll(NpuBench b, const std::string& list);
int npu_run(NpuBench b, const std::string& names, int gen, bool both);
int npu_time(NpuBench b, const std::string& names);
int npu_turns(NpuBench b, const std::string& nm);
int npu_ask(NpuBench b, const std::string& names, int gen, bool lookahead = true);
int npu_early(NpuBench b, const std::string& names, int gen);
int npu_talk(NpuBench b, const std::string& nm);
int npu_long(NpuBench b, const std::string& list);
int npu_follow(NpuBench b, const std::string& v);
int npu_write(NpuBench b, const std::string& list, int gen);
int npu_given(NpuBench b, const std::string& list, int width);
int npu_grow(NpuBench b, const std::string& nm);
int npu_grow_fails(NpuBench b, const std::string& nm);
int npu_room_fails(NpuBench b, const std::string& nm);
int npu_read(); // without a model
int npu_spread(NpuBench b, const std::string& nm);
int npu_grow_alone(NpuBench b, const std::string& nm);
int npu_room(NpuBench b, const std::string& v);
int npu_pictures(NpuBench b, const std::string& names);
int npu_waiting(NpuBench b, const std::string& nm);
int npu_beginning(NpuBench b, const std::string& nm);
int npu_draft_fails(NpuBench b, const std::string& list, int gen);
int npu_rows_missing(NpuBench b, const std::string& nm);
int npu_memory(NpuBench b, const std::string& nm);
int npu_repeat(NpuBench b, const std::string& v);
int npu_versus(NpuBench b, const std::string& v);

} // namespace tridrake::lab
