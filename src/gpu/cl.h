// The few OpenCL functions that TriDrake calls itself. OpenCL.dll comes with the GPU's driver and is loaded when it is needed, so that TriDrake neither
// links against it nor needs its headers.
#pragma once
#include <cstddef>
#include <cstdint>

namespace tridrake::cl {

using Handle = void*; // context, device, queue, program, kernel, memory, event
using Int = int32_t;
using Bits = uint64_t;

struct ImageFormat {
    uint32_t order, type;
};

struct ImageShape {
    uint32_t type;
    size_t width, height, depth, layers, row_bytes, slice_bytes;
    uint32_t levels, samples;
    Handle buffer;
};

constexpr uint32_t RGBA = 0x10B5, UNSIGNED_INT32 = 0x10DC, IMAGE1D_BUFFER = 0x10F6;
constexpr Bits READ_WRITE = 1, READ_ONLY = 4, USE_HOST_PTR = 8, SVM_FINE_GRAIN = 1024;
constexpr Bits PROFILING = 2; // a queue with a clock
constexpr uint32_t STARTED = 0x1282, ENDED = 0x1283;
constexpr uint32_t MOST_LANES = 0x11B0, LANES = 0x11B1,
                   PRIVATE_BYTES = 0x11B4; // of a kernel; private memory is slow, registers do not count
constexpr uint32_t BUILD_LOG = 0x1183, IMAGE_MAX_BUFFER_SIZE = 0x1040;
constexpr uint32_t PROGRAM_BINARY_SIZES = 0x1165, PROGRAM_BINARIES = 0x1166, DEVICE_NAME = 0x102B,
                   DRIVER_VERSION = 0x102D;

struct Functions {
    Handle (*clCreateBuffer)(Handle context, Bits flags, size_t size, void* host, Int* err);
    Handle (*clCreateImage)(Handle context, Bits flags, const ImageFormat*, const ImageShape*, void* host, Int* err);
    Int (*clReleaseMemObject)(Handle);
    void* (*clSVMAlloc)(Handle context, Bits flags, size_t size, uint32_t alignment);
    void (*clSVMFree)(Handle context, void*);
    Handle (*clCreateProgramWithSource)(Handle context, uint32_t count, const char** text, const size_t* sizes,
                                        Int* err);
    Handle (*clCreateProgramWithBinary)(Handle context, uint32_t devices, const Handle* device, const size_t* sizes,
                                        const uint8_t** data, Int* status, Int* err);
    Int (*clBuildProgram)(Handle program, uint32_t devices, const Handle* device, const char* options, void*, void*);
    Int (*clGetProgramBuildInfo)(Handle program, Handle device, uint32_t what, size_t size, void* to, size_t* needed);
    Int (*clGetProgramInfo)(Handle program, uint32_t what, size_t size, void* to, size_t* needed);
    Int (*clReleaseProgram)(Handle);
    Handle (*clCreateKernel)(Handle program, const char* name, Int* err);
    Int (*clReleaseKernel)(Handle);
    Int (*clSetKernelArg)(Handle kernel, uint32_t index, size_t size, const void* value);
    Int (*clSetKernelArgSVMPointer)(Handle kernel, uint32_t index, const void* value);
    Int (*clEnqueueNDRangeKernel)(Handle queue, Handle kernel, uint32_t dimensions, const size_t* offset,
                                  const size_t* global, const size_t* local, uint32_t waits, const Handle* wait_for,
                                  Handle* event);
    Int (*clFlush)(Handle queue);
    Int (*clFinish)(Handle queue);
    Int (*clGetKernelWorkGroupInfo)(Handle kernel, Handle device, uint32_t what, size_t size, void* to, size_t* needed);
    Handle (*clCreateCommandQueue)(Handle context, Handle device, Bits properties, Int* err);
    Int (*clReleaseCommandQueue)(Handle);
    Int (*clGetEventProfilingInfo)(Handle event, uint32_t what, size_t size, void* to, size_t* needed);
    Int (*clReleaseEvent)(Handle);
    Int (*clGetDeviceInfo)(Handle device, uint32_t what, size_t size, void* to, size_t* needed);
};

// nullptr: there is no OpenCL.dll, or it is too old
const Functions* functions();

} // namespace tridrake::cl
