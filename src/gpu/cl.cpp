#include "gpu/cl.h"
#include "base/windows.h"

namespace tridrake::cl {

const Functions* functions() {
    static Functions f;
    static const bool good = [] {
        const HMODULE library = LoadLibraryW(L"OpenCL.dll");
        if (!library) return false;
        bool all = true;
        auto get = [&](auto& function, const char* name) {
            function = (std::remove_reference_t<decltype(function)>) (void*) GetProcAddress(library, name);
            all = all && function;
        };
#define GET(name) get(f.name, #name)
        GET(clCreateBuffer);
        GET(clCreateImage);
        GET(clReleaseMemObject);
        GET(clSVMAlloc);
        GET(clSVMFree);
        GET(clCreateProgramWithSource);
        GET(clCreateProgramWithBinary);
        GET(clBuildProgram);
        GET(clGetProgramBuildInfo);
        GET(clGetProgramInfo);
        GET(clReleaseProgram);
        GET(clCreateKernel);
        GET(clReleaseKernel);
        GET(clSetKernelArg);
        GET(clSetKernelArgSVMPointer);
        GET(clEnqueueNDRangeKernel);
        GET(clFlush);
        GET(clFinish);
        GET(clGetKernelWorkGroupInfo);
        GET(clCreateCommandQueue);
        GET(clReleaseCommandQueue);
        GET(clGetEventProfilingInfo);
        GET(clReleaseEvent);
        GET(clGetDeviceInfo);
#undef GET
        return all;
    }();
    return good ? &f : nullptr;
}

} // namespace tridrake::cl
