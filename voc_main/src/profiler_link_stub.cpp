// profiler_link_stub.cpp
// Link-compatibility shim for statically linked libtorch (CUDA build).
// torch_cpu's profiler code always references Kineto's CUPTI / CUDA Runtime
// symbols. This project only does CPU inference and never enables the torch
// profiler, so minimal definitions are provided here to allow a fully static
// link without cupti64_*.dll / cudart DLLs.
// If the torch profiler is ever enabled, link the real CUPTI instead.

extern "C" {

// ---------- CUPTI ----------
// Arguments are ignored: these entries are only reached while profiling.
int cuptiActivityEnable(int, ...) { return 1; }
int cuptiActivityDisable(int, ...) { return 1; }
int cuptiActivityFlushAll(int, ...) { return 1; }
int cuptiActivityEnableDriverApi(int, ...) { return 1; }
int cuptiActivityEnableRuntimeApi(int, ...) { return 1; }
int cuptiActivityEnableCudaEventDeviceTimestamps(int, ...) { return 1; }
int cuptiActivityRegisterCallbacks(int, ...) { return 1; }
int cuptiActivityRegisterTimestampCallback(int, ...) { return 1; }
int cuptiActivitySetAttribute(int, ...) { return 1; }
int cuptiActivityGetNextRecord(int, ...) { return 1; }
int cuptiActivityGetNumDroppedRecords(int, ...) { return 1; }
int cuptiActivityPushExternalCorrelationId(int, ...) { return 1; }
int cuptiActivityPopExternalCorrelationId(int, ...) { return 1; }
int cuptiEnableDomain(int, ...) { return 1; }
int cuptiEnableCallback(int, ...) { return 1; }
int cuptiSubscribe(int, ...) { return 1; }
int cuptiUnsubscribe(int, ...) { return 1; }
int cuptiFinalize(int, ...) { return 1; }
int cuptiGetVersion(int* version, ...) { if (version) *version = 0; return 1; }
int cuptiGetResultString(int, const char** str, ...) { if (str) *str = "CUPTI disabled"; return 1; }
int cuptiGetCallbackName(int, unsigned, const char** name) { if (name) *name = ""; return 1; }

}  // extern "C"
