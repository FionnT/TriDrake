#include "gpu/programs.h"
#include "gpu/compiled.h"
#include "gpu/writer_cl.h" // made from writer.cl
#include <algorithm>
#include <cstring>
#include <mutex>
#include <thread>

namespace tridrake {

void Programs::fail(const char* what, const std::string& where) {
    static std::mutex one;
    std::lock_guard<std::mutex> hold(one);
    if (err) return;
    err = what;
    log = where;
}

void* Programs::take_bytes(size_t bytes) {
    void* p = f->clSVMAlloc(context, cl::READ_WRITE | cl::SVM_FINE_GRAIN, bytes, 0);
    if (!p) {
        fail("no memory for writing on the GPU", "");
        return nullptr;
    }
    memset(p, 0, bytes);
    memory.push_back(p);
    return p;
}

const char* Programs::open(ggml_backend_dev_t dev, const std::vector<std::string>& options, const std::string& lines) {
    f = cl::functions();
    if (!f) return "OpenCL.dll is too old";
    using Handles = void (*)(ggml_backend_dev_t, void**, void**, void**);
    const auto handles =
        (Handles) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_opencl_handles");
    if (!handles) return "this ggml-opencl.dll is too old for writing";
    handles(dev, &context, &device, &queue);
    if (watching) {
        cl::Int e = 0;
        own_queue = queue = f->clCreateCommandQueue(context, device, cl::PROFILING, &e);
        if (e) return "no queue with a clock";
    }
    // everything that the compiled programs depend on
    std::string about = about_device() + "\n" + WRITER_CL + lines;
    for (const std::string& o : options) about += "\n" + options_for(MOST, o);
    const Compiled file(Compiled::usual_folder(), about);
    kept = load(file.read(options.size() * MOST), options);
    if (kept) return nullptr;
    std::vector<std::thread> compilers; // the driver takes them one after the other, 1 to 2 s each
    for (int rows = 1; rows <= MOST; ++rows)
        for (int k = 0; k < (int) options.size(); ++k)
            compilers.emplace_back([&, k, rows] { compile(k, rows, options[k], lines); });
    for (auto& c : compilers) c.join();
    if (!err) file.write(compiled_code(options.size()));
    return err;
}

std::string Programs::options_for(int rows, const std::string& more) {
    return "-cl-std=CL3.0 -cl-mad-enable -cl-fast-relaxed-math -DT=" + std::to_string(rows) +
           " -DMOST=" + std::to_string(MOST) + more;
}

std::string Programs::about_device() const {
    std::string all;
    for (const uint32_t what : {cl::DEVICE_NAME, cl::DRIVER_VERSION}) { // the version names the compiler too
        char text[512] = {};
        f->clGetDeviceInfo(device, what, sizeof text - 1, text, nullptr);
        all += std::string(text) + "\n";
    }
    return all;
}

bool Programs::load(const std::vector<std::vector<uint8_t>>& code, const std::vector<std::string>& options) {
    if (code.empty()) return false;
    bool good = true;
    for (int k = 0; k < (int) options.size(); ++k)
        for (int rows = 1; rows <= MOST && good; ++rows) {
            const auto& c = code[size_t(k) * MOST + rows - 1];
            const uint8_t* const data = c.data();
            const size_t size = c.size();
            cl::Int status = 0, e = 0;
            const cl::Handle p =
                f->clCreateProgramWithBinary(context, 1, &device, &size, (const uint8_t**) &data, &status, &e);
            compiled[k][rows] = p;
            good = p && !e && !status &&
                   !f->clBuildProgram(p, 1, &device, options_for(rows, options[k]).c_str(), nullptr, nullptr);
        }
    if (good) return true;
    for (auto& set : compiled) // the driver does not want them after all
        for (cl::Handle& p : set) {
            if (p) f->clReleaseProgram(p);
            p = nullptr;
        }
    return false;
}

std::vector<std::vector<uint8_t>> Programs::compiled_code(size_t sets) const {
    std::vector<std::vector<uint8_t>> all;
    for (size_t k = 0; k < sets; ++k)
        for (int rows = 1; rows <= MOST; ++rows) {
            size_t bytes = 0;
            if (f->clGetProgramInfo(compiled[k][rows], cl::PROGRAM_BINARY_SIZES, sizeof bytes, &bytes, nullptr) ||
                !bytes)
                return {};
            std::vector<uint8_t> code(bytes);
            uint8_t* to = code.data();
            if (f->clGetProgramInfo(compiled[k][rows], cl::PROGRAM_BINARIES, sizeof to, &to, nullptr)) return {};
            all.push_back(std::move(code));
        }
    return all;
}

void Programs::compile(int which, int rows, const std::string& more, const std::string& lines) {
    const char* const text[] = {WRITER_CL, lines.c_str()};
    const size_t size[] = {strlen(WRITER_CL), lines.size()};
    cl::Int e = 0;
    const cl::Handle p = f->clCreateProgramWithSource(context, 2, (const char**) text, size, &e);
    if (e) return fail("the GPU did not take the programs for writing", std::to_string(e));
    compiled[which][rows] = p;
    const std::string options = options_for(rows, more);
    if (!f->clBuildProgram(p, 1, &device, options.c_str(), nullptr, nullptr)) return;
    size_t n = 0;
    f->clGetProgramBuildInfo(p, device, cl::BUILD_LOG, 0, nullptr, &n);
    std::string said(n, 0);
    f->clGetProgramBuildInfo(p, device, cl::BUILD_LOG, n, said.data(), nullptr);
    fail("the GPU's compiler does not take the programs for writing", said);
}

cl::Handle Programs::kernel(int rows, const char* name) {
    if (err) return nullptr;
    cl::Int e = 0;
    const cl::Handle k = f->clCreateKernel(compiled[set][rows], name, &e);
    if (e) {
        fail("a program for writing is missing", name);
        return nullptr;
    }
    kernels.push_back(k);
    return k;
}

Programs::Image Programs::image(const void* base, size_t bytes) {
    Picture& p = images[base];
    if (p.image || err) return {p.image, base};
    cl::Int e = 0;
    const size_t size = bytes / 16 * 16;
    const cl::Handle b =
        f->clCreateBuffer(context, cl::READ_ONLY | cl::USE_HOST_PTR, size, const_cast<void*>(base), &e);
    p.buffer = b;
    const cl::ImageFormat format = {cl::RGBA, cl::UNSIGNED_INT32};
    cl::ImageShape shape = {};
    shape.type = cl::IMAGE1D_BUFFER;
    shape.width = size / 16;
    shape.buffer = b;
    if (!e) p.image = f->clCreateImage(context, cl::READ_ONLY, &format, &shape, nullptr, &e);
    if (e) fail("the GPU did not take the weights as an image", std::to_string(e));
    return {p.image, base};
}

void Programs::release(const Picture& p) {
    if (p.image) f->clReleaseMemObject(p.image);
    if (p.buffer) f->clReleaseMemObject(p.buffer);
}

void Programs::forget(const void* base) {
    const auto it = images.find(base);
    if (it == images.end()) return;
    release(it->second);
    images.erase(it);
}

void Programs::moved(const std::vector<Move>& moves) {
    for (Fixed& a : fixed) {
        const auto m = std::find_if(moves.begin(), moves.end(),
                                    [&](const Move& m) { return a.at >= m.was && a.at < m.was + m.bytes; });
        if (m == moves.end()) continue;
        a.at = m->now + (a.at - m->was);
        const Image x = a.image ? image(a.at, m->bytes) : Image{};
        if (a.image ? !x.memory || f->clSetKernelArg(a.kernel, a.argument, sizeof(cl::Handle), &x.memory)
                    : f->clSetKernelArgSVMPointer(a.kernel, a.argument, a.at)) {
            unbound = true;
            fail("a program does not take the weights at their new place", "");
            return;
        }
    }
}

void Programs::moved() {
    unbound = false;
    for (const Place& p : movable)
        if (f->clSetKernelArgSVMPointer(p.kernel, p.argument, (*p.what.tensor)->data)) {
            unbound = true;
            fail("a program does not take the new cache", "");
        }
}

bool Programs::breaks(const Call& c) {
    if (break_in < 0 || break_in--) return false;
    hurry(); // so what came before is at work now
    fail("broken on purpose, for a test, at", c.name);
    on_purpose = true;
    lost = break_all;
    return true;
}

bool Programs::start(const Call& c, size_t groups) {
    if (err || breaks(c)) return false;
    const size_t all = groups * c.lanes;
    cl::Handle event = nullptr;
    if (f->clEnqueueNDRangeKernel(queue, c.kernel, 1, nullptr, &all, &c.lanes, 0, nullptr,
                                  watching ? &event : nullptr)) {
        fail("the GPU did not take a program", c.name);
        return false;
    }
    ++unfinished;
    if (watching) events.push_back({c.name, event});
    return true;
}

size_t Programs::lanes_of(cl::Handle kernel) const {
    size_t size[3] = {};
    f->clGetKernelWorkGroupInfo(kernel, device, cl::LANES, sizeof size, size, nullptr);
    return size[0];
}

std::pair<size_t, size_t> Programs::needs(const Call& c) const {
    uint64_t bytes = 0;
    size_t lanes = 0;
    f->clGetKernelWorkGroupInfo(c.kernel, device, cl::PRIVATE_BYTES, 8, &bytes, nullptr);
    f->clGetKernelWorkGroupInfo(c.kernel, device, cl::MOST_LANES, sizeof lanes, &lanes, nullptr);
    return {size_t(bytes), lanes};
}

void Programs::hurry() {
    f->clFlush(queue);
}

bool Programs::drain() {
    // The queue works in order, so when this succeeds everything before has ended, whether well or not. If finish() has failed, this is the second try.
    if (lost || f->clFinish(queue)) return false;
    unfinished = 0;
    if (unbound) return true; // the error stays
    err = nullptr;
    log.clear();
    on_purpose = false;
    return true;
}

bool Programs::finish() {
    if (lost || f->clFinish(queue)) {
        fail("the GPU did not finish", "");
        return false;
    }
    unfinished = 0;
    for (auto& [name, event] : events) {
        uint64_t start = 0, end = 0;
        f->clGetEventProfilingInfo(event, cl::STARTED, 8, &start, nullptr);
        f->clGetEventProfilingInfo(event, cl::ENDED, 8, &end, nullptr);
        f->clReleaseEvent(event);
        seen.push_back({name, start / 1e6, end / 1e6});
    }
    events.clear();
    return true;
}

bool Programs::close() {
    if (!context) return true;
    const bool stopped = !lost && !f->clFinish(queue);
    for (cl::Handle k : kernels) f->clReleaseKernel(k);
    for (auto& one : compiled)
        for (cl::Handle& p : one) {
            if (p) f->clReleaseProgram(p);
            p = nullptr;
        }
    for (auto& [b, p] : images) release(p);
    if (stopped)
        for (void* p : memory) f->clSVMFree(context, p);
    kernels.clear();
    movable.clear();
    images.clear();
    fixed.clear();
    memory.clear();
    if (own_queue) f->clReleaseCommandQueue(own_queue);
    own_queue = context = nullptr;
    return stopped;
}

} // namespace tridrake
