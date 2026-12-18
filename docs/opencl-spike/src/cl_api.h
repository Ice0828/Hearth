// Minimal OpenCL dynamic loader (no link-time libOpenCL dependency).
// The device's /vendor/lib64/libOpenCL.so is loaded with dlopen so the same
// binary works under adb shell regardless of Android linker namespace rules.
#pragma once

#include <CL/cl.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <string>

struct ClApi {
    void * handle = nullptr;
    decltype(&clGetPlatformIDs)      GetPlatformIDs = nullptr;
    decltype(&clGetPlatformInfo)     GetPlatformInfo = nullptr;
    decltype(&clGetDeviceIDs)        GetDeviceIDs = nullptr;
    decltype(&clGetDeviceInfo)       GetDeviceInfo = nullptr;
    decltype(&clCreateContext)       CreateContext = nullptr;
    decltype(&clCreateCommandQueue)  CreateCommandQueue = nullptr;
    decltype(&clReleaseCommandQueue) ReleaseCommandQueue = nullptr;
    decltype(&clReleaseContext)      ReleaseContext = nullptr;
    decltype(&clCreateProgramWithSource) CreateProgramWithSource = nullptr;
    decltype(&clBuildProgram)        BuildProgram = nullptr;
    decltype(&clGetProgramBuildInfo) GetProgramBuildInfo = nullptr;
    decltype(&clGetProgramInfo)      GetProgramInfo = nullptr;
    decltype(&clReleaseProgram)      ReleaseProgram = nullptr;
    decltype(&clCreateKernel)        CreateKernel = nullptr;
    decltype(&clSetKernelArg)        SetKernelArg = nullptr;
    decltype(&clGetKernelWorkGroupInfo) GetKernelWorkGroupInfo = nullptr;
    decltype(&clReleaseKernel)       ReleaseKernel = nullptr;
    decltype(&clCreateBuffer)        CreateBuffer = nullptr;
    decltype(&clEnqueueWriteBuffer)  EnqueueWriteBuffer = nullptr;
    decltype(&clEnqueueReadBuffer)   EnqueueReadBuffer = nullptr;
    decltype(&clEnqueueNDRangeKernel) EnqueueNDRangeKernel = nullptr;
    decltype(&clFinish)              Finish = nullptr;
    decltype(&clWaitForEvents)       WaitForEvents = nullptr;
    decltype(&clGetEventProfilingInfo) GetEventProfilingInfo = nullptr;
    decltype(&clReleaseEvent)        ReleaseEvent = nullptr;
    decltype(&clReleaseMemObject)    ReleaseMemObject = nullptr;
};

inline bool cl_api_load(ClApi & api, const char * path, std::string & err_out) {
    api = ClApi{};
    dlerror();
    api.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        const char * e = dlerror();
        err_out = e ? e : "dlopen failed (no dlerror)";
        return false;
    }
#define LOAD_ONE(member, fn) do { \
        void * sym = dlsym(api.handle, #fn); \
        if (!sym) { err_out = std::string("dlsym failed: ") + #fn; dlclose(api.handle); api.handle = nullptr; return false; } \
        api.member = reinterpret_cast<decltype(&fn)>(sym); \
    } while (0)
    LOAD_ONE(GetPlatformIDs, clGetPlatformIDs);
    LOAD_ONE(GetPlatformInfo, clGetPlatformInfo);
    LOAD_ONE(GetDeviceIDs, clGetDeviceIDs);
    LOAD_ONE(GetDeviceInfo, clGetDeviceInfo);
    LOAD_ONE(CreateContext, clCreateContext);
    LOAD_ONE(CreateCommandQueue, clCreateCommandQueue);
    LOAD_ONE(ReleaseCommandQueue, clReleaseCommandQueue);
    LOAD_ONE(ReleaseContext, clReleaseContext);
    LOAD_ONE(CreateProgramWithSource, clCreateProgramWithSource);
    LOAD_ONE(BuildProgram, clBuildProgram);
    LOAD_ONE(GetProgramBuildInfo, clGetProgramBuildInfo);
    LOAD_ONE(GetProgramInfo, clGetProgramInfo);
    LOAD_ONE(ReleaseProgram, clReleaseProgram);
    LOAD_ONE(CreateKernel, clCreateKernel);
    LOAD_ONE(SetKernelArg, clSetKernelArg);
    LOAD_ONE(GetKernelWorkGroupInfo, clGetKernelWorkGroupInfo);
    LOAD_ONE(ReleaseKernel, clReleaseKernel);
    LOAD_ONE(CreateBuffer, clCreateBuffer);
    LOAD_ONE(EnqueueWriteBuffer, clEnqueueWriteBuffer);
    LOAD_ONE(EnqueueReadBuffer, clEnqueueReadBuffer);
    LOAD_ONE(EnqueueNDRangeKernel, clEnqueueNDRangeKernel);
    LOAD_ONE(Finish, clFinish);
    LOAD_ONE(WaitForEvents, clWaitForEvents);
    LOAD_ONE(GetEventProfilingInfo, clGetEventProfilingInfo);
    LOAD_ONE(ReleaseEvent, clReleaseEvent);
    LOAD_ONE(ReleaseMemObject, clReleaseMemObject);
#undef LOAD_ONE
    return true;
}

inline const char * cl_err_str(cl_int e) {
    switch (e) {
        case CL_SUCCESS: return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
        case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
        case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
        case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
        case CL_INVALID_DEVICE_TYPE: return "CL_INVALID_DEVICE_TYPE";
        case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
        case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
        case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
        case CL_INVALID_QUEUE_PROPERTIES: return "CL_INVALID_QUEUE_PROPERTIES";
        case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
        case CL_INVALID_PROGRAM_EXECUTABLE: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case CL_INVALID_KERNEL_NAME: return "CL_INVALID_KERNEL_NAME";
        case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
        case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
        case CL_INVALID_ARG_VALUE: return "CL_INVALID_ARG_VALUE";
        case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
        case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
        case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
        case CL_INVALID_WORK_DIMENSION: return "CL_INVALID_WORK_DIMENSION";
        case CL_INVALID_EVENT: return "CL_INVALID_EVENT";
        case CL_INVALID_EVENT_WAIT_LIST: return "CL_INVALID_EVENT_WAIT_LIST";
        case CL_INVALID_BUFFER_SIZE: return "CL_INVALID_BUFFER_SIZE";
        case CL_INVALID_HOST_PTR: return "CL_INVALID_HOST_PTR";
        case CL_INVALID_OPERATION: return "CL_INVALID_OPERATION";
        default: return "CL_UNKNOWN_ERROR";
    }
}

#define CL_CHK(api, expr) do { \
    cl_int _e = (expr); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "OpenCL error %d (%s) at %s:%d: %s\n", (int)_e, cl_err_str(_e), __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (0)
